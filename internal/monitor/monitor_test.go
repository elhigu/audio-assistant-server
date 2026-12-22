package monitor

// Monitor tests mirror the Python oracle's terminal-monitor suite:
//
//	tests/unit/test_terminal_monitor.py (15 tests)
//	tests/integration/test_monitor_outputs.py (2 tests)
//
// The oracle injected io.StringIO; the Go monitor takes an io.Writer, so
// every test renders through a mutex-guarded bytes.Buffer (the refresh
// goroutine and the test goroutine can both write under -race).
//
// Assertions pin the oracle's exact render strings: width-60 "=" rules,
// "OK/!!/XX/??" component markers, "%.1f dBFS", "15:04:05" times,
// ">80 -> [:77] + ..." transcript truncation, and
// "#" * clamp(int(score*20), 0, 20) scoreboard bars.
//
// The oracle's sink() is not part of the Go interface (the brief pins
// New/Start/Stop/LogEvent/RenderSnapshot only); its two sink tests map
// onto Start's periodic rendering and LogEvent here.

import (
	"bytes"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"audioserver/internal/events"
)

// ts mirrors the oracle suite's TS = datetime(2026, 12, 10, 12, 0, 0).
var ts = time.Date(2026, time.December, 10, 12, 0, 0, 0, time.Local)

// ---------------------------------------------------------------- fakes

// syncBuffer is a goroutine-safe bytes.Buffer: the refresh goroutine and
// the test goroutine both touch it under -race.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

// panicWriter panics on every Write — the "subscriber exceptions
// contained" seam: the monitor must survive a broken sink.
type panicWriter struct{}

func (panicWriter) Write([]byte) (int, error) { panic("sink exploded") }

// ------------------------------------------------------------- builders

func f64(v float64) *float64 { return &v }
func str(v string) *string   { return &v }

// populatedStore mirrors _populated_store: cam_1 (udp, -12.5 dBFS,
// ingress ok, 7 buffered), mic_broken (microphone, no level, ingress
// down), and one wakeword score (Hey Jarvis 0.87).
func populatedStore() *events.Store {
	store := events.NewStore(50, 20, ts)
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID: "cam_1", SourceKind: "udp", LastSeen: ts,
		AudioLevelDBFS: f64(-12.5), IngressOK: true, BufferDepthPackets: 7,
	})
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID: "mic_broken", SourceKind: "microphone", LastSeen: ts,
		IngressOK: false,
	})
	store.UpdateWakewordScore("Hey Jarvis", 0.87)
	return store
}

// fullEvent mirrors the oracle's speech_detected DetectionEvent used
// throughout the suite.
func fullEvent() events.Event {
	return events.Event{
		EventType: "speech_detected", Timestamp: ts, DeviceID: "cam_1",
		WakewordPhrase: str("Hey Jarvis"), WakewordScores: []float64{0.87},
		SpeakerID: str("speaker_a"), SpeakerConfidence: f64(0.88),
		Transcription: str("start monitoring now"),
	}
}

func newMonitor(store *events.Store, bus *events.Bus, mode string, available func() bool, w *syncBuffer) *Monitor {
	return New(store, bus, mode, available, w, time.Hour)
}

func renderLines(text string) []string { return strings.Split(text, "\n") }

func hasLine(text, want string) bool { return slices.Contains(renderLines(text), want) }

// bar renders the expected scoreboard bar: "#" * clamp(n, 0, 20).
func bar(n int) string { return strings.Repeat("#", max(0, min(n, 20))) }

// ---------------------------------------------------------------- render

// TestRenderSnapshot_HeaderAndStartedTime mirrors
// test_renders_stable_text_with_header_and_start_time: stable text with
// width-60 "=" rules around the header and a parseable ISO-8601 store
// start time (the oracle parses with datetime.fromisoformat).
func TestRenderSnapshot_HeaderAndStartedTime(t *testing.T) {
	text := newMonitor(populatedStore(), nil, "", nil, &syncBuffer{}).RenderSnapshot()

	lines := renderLines(text)
	rule := strings.Repeat("=", 60)
	if lines[0] != rule {
		t.Errorf("first line = %q, want width-60 '=' rule", lines[0])
	}
	if len(lines) < 2 || lines[1] != "AUDIO MONITORING BENCHMARK - STATUS" {
		t.Errorf("header line = %q, want %q", lines[1], "AUDIO MONITORING BENCHMARK - STATUS")
	}
	if len(lines) < 3 || lines[2] != rule {
		t.Errorf("third line = %q, want width-60 '=' rule", lines[2])
	}
	if lines[len(lines)-1] != rule {
		t.Errorf("last line = %q, want width-60 '=' rule", lines[len(lines)-1])
	}

	started := ""
	found := false
	for _, line := range lines {
		if rest, ok := strings.CutPrefix(line, "Started: "); ok {
			started, found = rest, true
			break
		}
	}
	if !found {
		t.Fatal("no 'Started: ' line in snapshot")
	}
	got, err := time.Parse("2006-01-02T15:04:05", started)
	if err != nil {
		t.Fatalf("Started %q is not valid ISO-8601: %v", started, err)
	}
	// Compare wall-clock fields: the offset-free render has no zone, so
	// time.Parse yields UTC while ts is local — the instants differ but
	// the rendered wall time must equal the store's start time.
	const layout = "2006-01-02T15:04:05"
	if got.Format(layout) != ts.Format(layout) {
		t.Errorf("Started = %q, want wall-clock %q", started, ts.Format(layout))
	}
}

// TestRenderSnapshot_ComponentMarkers mirrors
// test_renders_component_status_with_markers: values map to exactly
// "OK", "!!", "XX"; unknown values fall back to "??".
func TestRenderSnapshot_ComponentMarkers(t *testing.T) {
	store := populatedStore()
	store.SetComponentStatus("udp", "ok")
	store.SetComponentStatus("wakeword", "degraded")
	store.SetComponentStatus("stt", "error")
	store.SetComponentStatus("misc", "weird")
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{
		"  udp: [OK] (ok)",
		"  wakeword: [!!] (degraded)",
		"  stt: [XX] (error)",
		"  misc: [??] (weird)",
	} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing component line %q:\n%s", want, text)
		}
	}
}

// TestRenderSnapshot_DeviceIngress mirrors test_renders_device_ingress_state:
// exact device line with ingress ok/DOWN, "%.1f dBFS" (or n/a), buffer
// depth, and last_seen as 15:04:05.
func TestRenderSnapshot_DeviceIngress(t *testing.T) {
	text := newMonitor(populatedStore(), nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{
		"  cam_1 (udp) ingress=ok audio=-12.5 dBFS buffered=7 last_seen=12:00:00",
		"  mic_broken (microphone) ingress=DOWN audio=n/a buffered=0 last_seen=12:00:00",
	} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing device line %q:\n%s", want, text)
		}
	}
}

// TestRenderSnapshot_LatestDetection mirrors
// test_renders_latest_detection_fields: Type/Time/Device plus
// only-when-set Wake phrase / Speaker (with confidence) / Transcript.
func TestRenderSnapshot_LatestDetection(t *testing.T) {
	store := populatedStore()
	store.AddEvent(fullEvent())
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{
		"Latest Detection:",
		"  Type: speech_detected",
		"  Time: 12:00:00",
		"  Device: cam_1",
		"  Wake phrase: 'Hey Jarvis' (0.87)",
		"  Speaker: speaker_a (0.88)",
		"  Transcript: start monitoring now",
	} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing detection line %q:\n%s", want, text)
		}
	}
	if strings.Contains(text, "Error:") {
		t.Errorf("no error set, but snapshot has an Error line:\n%s", text)
	}
}

// TestRenderSnapshot_NoLatestDetectionOmitsBlock: the block renders
// only when a detection is pinned.
func TestRenderSnapshot_NoLatestDetectionOmitsBlock(t *testing.T) {
	text := newMonitor(populatedStore(), nil, "", nil, &syncBuffer{}).RenderSnapshot()
	if strings.Contains(text, "Latest Detection:") {
		t.Errorf("snapshot must omit the Latest Detection block when none is pinned:\n%s", text)
	}
}

// TestRenderSnapshot_RecentEvents mirrors test_renders_recent_events:
// the header plus one "  - <event_line>" per event, oldest -> newest,
// with speaker/transcript defaulting to "-".
func TestRenderSnapshot_RecentEvents(t *testing.T) {
	store := populatedStore()
	first := events.Event{EventType: "wakeword_detected", Timestamp: ts, DeviceID: "cam_1"}
	second := first
	second.Timestamp = ts.Add(time.Second)
	store.AddEvent(first)
	store.AddEvent(second)
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	wantFirst := "  - 12:00:00 wakeword_detected device=cam_1 speaker=- transcript=-"
	wantSecond := "  - 12:00:01 wakeword_detected device=cam_1 speaker=- transcript=-"
	if !hasLine(text, "Recent Events:") {
		t.Errorf("snapshot missing 'Recent Events:' header:\n%s", text)
	}
	lines := renderLines(text)
	iFirst, iSecond := slices.Index(lines, wantFirst), slices.Index(lines, wantSecond)
	if iFirst < 0 || iSecond < 0 {
		t.Errorf("snapshot missing recent-event lines %q / %q:\n%s", wantFirst, wantSecond, text)
		return
	}
	if iFirst >= iSecond {
		t.Errorf("recent events must render oldest -> newest: %d !< %d", iFirst, iSecond)
	}
}

// TestRenderSnapshot_RecentEventsLastFive pins the oracle's
// list(snapshot.recent_events)[-5:] slice: newest kept, oldest dropped.
func TestRenderSnapshot_RecentEventsLastFive(t *testing.T) {
	store := populatedStore()
	for i := range 7 {
		store.AddEvent(events.Event{
			EventType: "wakeword_detected",
			Timestamp: ts.Add(time.Duration(i) * time.Second),
			DeviceID:  "cam_1",
		})
	}
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	eventLines := 0
	for _, line := range renderLines(text) {
		if strings.Contains(line, "wakeword_detected device=cam_1") && strings.HasPrefix(line, "  - ") {
			eventLines++
		}
	}
	if eventLines != 5 {
		t.Errorf("recent events block shows %d events, want 5:\n%s", eventLines, text)
	}
	if !strings.Contains(text, "12:00:06 wakeword_detected") {
		t.Errorf("newest event dropped:\n%s", text)
	}
	if strings.Contains(text, "12:00:00 wakeword_detected") {
		t.Errorf("oldest event should be outside the last-5 window:\n%s", text)
	}
}

// TestRenderSnapshot_RecentErrors mirrors test_renders_recent_errors.
func TestRenderSnapshot_RecentErrors(t *testing.T) {
	store := populatedStore()
	store.AddError("model exploded")
	store.AddError("probe failed")
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{"Recent Errors:", "  - model exploded", "  - probe failed"} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing %q:\n%s", want, text)
		}
	}
}

// TestRenderSnapshot_WakewordScoreboard mirrors
// test_renders_wakeword_scoreboard: "{phrase}: {%.2f} [{bar}]".
func TestRenderSnapshot_WakewordScoreboard(t *testing.T) {
	text := newMonitor(populatedStore(), nil, "", nil, &syncBuffer{}).RenderSnapshot()
	want := fmt.Sprintf("  Hey Jarvis: 0.87 [%s]", bar(17)) // int(0.87*20) == 17
	if !hasLine(text, want) {
		t.Errorf("snapshot missing scoreboard line %q:\n%s", want, text)
	}
}

// TestRenderSnapshot_ScoreboardBarClamping pins the oracle's
// "#" * max(0, min(20, int(score * 20))): 1.5 -> 20 '#', -0.2 -> 0.
func TestRenderSnapshot_ScoreboardBarClamping(t *testing.T) {
	store := populatedStore()
	store.UpdateWakewordScore("over", 1.5)
	store.UpdateWakewordScore("under", -0.2)
	store.UpdateWakewordScore("half", 0.5)
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{
		fmt.Sprintf("  over: 1.50 [%s]", bar(30)),   // clamped to 20
		fmt.Sprintf("  under: -0.20 [%s]", bar(-4)), // clamped to 0
		fmt.Sprintf("  half: 0.50 [%s]", bar(10)),
	} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing scoreboard line %q:\n%s", want, text)
		}
	}
}

// TestRenderSnapshot_STTBackend mirrors
// test_renders_stt_mode_and_service_availability (+ the available twin):
// "STT Backend: mode=... service=available|unavailable|unknown". A nil
// sttAvailable seam stands in for the oracle's stt=None, which renders
// mode "local" (getattr default) and availability "unknown".
func TestRenderSnapshot_STTBackend(t *testing.T) {
	tests := []struct {
		name      string
		mode      string
		available func() bool
		want      string
	}{
		{
			"service_unavailable", "service_with_fallback",
			func() bool { return false },
			"STT Backend: mode=service_with_fallback service=unavailable",
		},
		{
			"local_available", "local",
			func() bool { return true },
			"STT Backend: mode=local service=available",
		},
		{
			"nil_seam_unknown", "", nil,
			"STT Backend: mode=local service=unknown",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			text := newMonitor(populatedStore(), nil, tc.mode, tc.available, &syncBuffer{}).RenderSnapshot()
			if !hasLine(text, tc.want) {
				t.Errorf("snapshot missing %q:\n%s", tc.want, text)
			}
		})
	}
}

// TestRenderSnapshot_EmptyState pins the empty-state lines:
// "(none reported)", "(no devices)", "(none)" — and the absence of the
// conditional blocks (no detection, no errors, no scores).
func TestRenderSnapshot_EmptyState(t *testing.T) {
	store := events.NewStore(50, 20, ts)
	text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{"  (none reported)", "  (no devices)", "  (none)"} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing empty-state line %q:\n%s", want, text)
		}
	}
	for _, absent := range []string{"Recent Errors:", "Latest Detection:", "Wakeword Scores:"} {
		if strings.Contains(text, absent) {
			t.Errorf("empty store must not render %q:\n%s", absent, text)
		}
	}
}

// TestRenderSnapshot_TranscriptTruncation pins the oracle's
// len > 80 -> transcript[:77] + "..." rule in the detection block. The
// oracle counts CODE POINTS (Python str), never bytes: the multibyte
// cases fail if the implementation reverts to byte len()/slicing —
// "multibyte_60_runes_120_bytes_kept" would truncate a whole transcript
// (and split a rune), and "multibyte_over_80_runes" would emit invalid
// UTF-8 instead of the exact 77-rune prefix.
func TestRenderSnapshot_TranscriptTruncation(t *testing.T) {
	tests := []struct {
		name       string
		transcript string
		want       string
	}{
		{"over_80_truncated", strings.Repeat("x", 90), strings.Repeat("x", 77) + "..."},
		{"exactly_80_kept", strings.Repeat("y", 80), strings.Repeat("y", 80)},
		{"short_kept", "turn on the lights", "turn on the lights"},
		// 60 runes but 120 bytes: <= 80 code points -> kept whole (the
		// oracle's len() is on str; a byte-based len(s) > 80 check would
		// wrongly truncate here).
		{"multibyte_60_runes_120_bytes_kept", strings.Repeat("é", 60), strings.Repeat("é", 60)},
		// 90 runes (180 bytes): > 80 code points -> exactly 77 runes +
		// "..."; a byte s[:77] slice would cut mid-rune (invalid UTF-8).
		{"multibyte_over_80_runes_truncated", strings.Repeat("é", 90), strings.Repeat("é", 77) + "..."},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			store := populatedStore()
			e := fullEvent()
			e.Transcription = str(tc.transcript)
			store.AddEvent(e)
			text := newMonitor(store, nil, "", nil, &syncBuffer{}).RenderSnapshot()
			if want := "  Transcript: " + tc.want; !hasLine(text, want) {
				t.Errorf("snapshot missing %q:\n%s", want, text)
			}
			if !utf8.ValidString(text) {
				t.Errorf("snapshot contains invalid UTF-8 (split rune):\n%q", text)
			}
		})
	}
}

// TestRenderSnapshot_PanicContained: rendering is panic-recovered — even
// a nil store (a payload the render code cannot handle) must not raise.
func TestRenderSnapshot_PanicContained(t *testing.T) {
	m := New(nil, nil, "", nil, &syncBuffer{}, time.Hour)
	text := m.RenderSnapshot()
	if !strings.Contains(text, "AUDIO MONITORING") {
		t.Errorf("panic-contained render lost the header:\n%s", text)
	}
}

// ---------------------------------------------------------------- logging

// TestLogEvent_WritesEventLine mirrors
// test_log_event_writes_event_fields_to_stream: exactly
// "EVENT <event_line>\n" with every field.
func TestLogEvent_WritesEventLine(t *testing.T) {
	buf := &syncBuffer{}
	m := newMonitor(populatedStore(), nil, "", nil, buf)
	m.LogEvent(fullEvent())

	want := "EVENT 12:00:00 speech_detected device=cam_1 speaker=speaker_a transcript=start monitoring now\n"
	if got := buf.String(); got != want {
		t.Errorf("LogEvent wrote %q, want %q", got, want)
	}
}

// TestLogEvent_ErrorAndMissingFields: the error suffix only when set;
// speaker/transcript default to "-". Mirrors the oracle's
// detection_error sink case.
func TestLogEvent_ErrorAndMissingFields(t *testing.T) {
	buf := &syncBuffer{}
	m := newMonitor(populatedStore(), nil, "", nil, buf)
	m.LogEvent(events.Event{
		EventType: "detection_error", Timestamp: ts, DeviceID: "cam_1",
		Error: str("model exploded"),
	})

	want := "EVENT 12:00:00 detection_error device=cam_1 speaker=- transcript=- error=model exploded\n"
	if got := buf.String(); got != want {
		t.Errorf("LogEvent wrote %q, want %q", got, want)
	}
}

// TestLogEvent_PlaybackStartedLatency: playback_started lines append the
// ms fields + item id (only-when-set) for log-based latency analysis;
// an event without them keeps the plain line.
func TestLogEvent_PlaybackStartedLatency(t *testing.T) {
	buf := &syncBuffer{}
	m := newMonitor(populatedStore(), nil, "", nil, buf)
	m.LogEvent(events.Event{
		EventType: "playback_started", Timestamp: ts, DeviceID: "udp_primary",
		Metadata: map[string]any{
			"device_label":   "microphone",
			"item_id":        "tts-1-0",
			"first_audio_ms": 1234,
			"queue_ms":       56,
		},
	})

	want := "EVENT 12:00:00 playback_started device=udp_primary speaker=- transcript=- first_audio_ms=1234 queue_ms=56 item=tts-1-0\n"
	if got := buf.String(); got != want {
		t.Errorf("LogEvent wrote %q, want %q", got, want)
	}
	// No latency metadata -> plain line (no empty suffix).
	buf2 := &syncBuffer{}
	newMonitor(populatedStore(), nil, "", nil, buf2).LogEvent(events.Event{
		EventType: "playback_started", Timestamp: ts, DeviceID: "udp_primary",
	})
	want2 := "EVENT 12:00:00 playback_started device=udp_primary speaker=- transcript=-\n"
	if got := buf2.String(); got != want2 {
		t.Errorf("LogEvent without latency metadata wrote %q, want %q", got, want2)
	}
}

// TestLogEvent_NeverPanicsOnGarbage mirrors
// test_log_event_never_raises_on_bad_event: the zero Event (every
// pointer nil — the Go stand-in for the oracle's log_event(object()))
// must not raise and must still produce a stable line.
func TestLogEvent_NeverPanicsOnGarbage(t *testing.T) {
	buf := &syncBuffer{}
	m := newMonitor(populatedStore(), nil, "", nil, buf)
	m.LogEvent(events.Event{})
	m.LogEvent(events.Event{Error: str("")}) // empty error -> no suffix

	want := "EVENT 00:00:00  device= speaker=- transcript=-\n"
	if got := buf.String(); !strings.Contains(got, want) {
		t.Errorf("garbage event line = %q, want it to contain %q", got, want)
	}
}

// ---------------------------------------------------------------- lifecycle

// TestStart_RendersPeriodicallyWithoutTTY mirrors
// test_start_renders_periodically_without_tty: no TTY needed, and the
// FIRST render happens at +renderInterval, not immediately (Python
// parity: Event.wait precedes the first write).
func TestStart_RendersPeriodicallyWithoutTTY(t *testing.T) {
	buf := &syncBuffer{}
	m := New(populatedStore(), nil, "", nil, buf, 50*time.Millisecond)
	m.Start()
	defer m.Stop()

	if got := buf.String(); got != "" {
		t.Errorf("first render must happen at +interval, not immediately; buffer after Start = %q", got)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if strings.Count(buf.String(), "AUDIO MONITORING") >= 2 {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("expected at least 2 periodic renders within 2s, got:\n%s", buf.String())
}

// TestStop_HaltsRefresh mirrors test_stop_halts_refresh_thread: count
// writes, Stop, wait, count again — no further renders.
func TestStop_HaltsRefresh(t *testing.T) {
	buf := &syncBuffer{}
	m := New(populatedStore(), nil, "", nil, buf, 20*time.Millisecond)
	m.Start()

	deadline := time.Now().Add(2 * time.Second)
	for strings.Count(buf.String(), "AUDIO MONITORING") < 1 && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	m.Stop()

	count := strings.Count(buf.String(), "AUDIO MONITORING")
	if count == 0 {
		t.Fatal("expected at least one render before Stop")
	}
	time.Sleep(100 * time.Millisecond) // five missed ticks at 20ms
	if again := strings.Count(buf.String(), "AUDIO MONITORING"); again != count {
		t.Errorf("renders continued after Stop: %d -> %d", count, again)
	}
}

// TestPanickingWriter_Contained pins "a writer that panics on Write ->
// server survives": LogEvent never raises, and the refresh goroutine's
// render writes are recovered (an escaped panic would kill the test
// binary, failing the suite outright).
func TestPanickingWriter_Contained(t *testing.T) {
	m := New(populatedStore(), nil, "", nil, panicWriter{}, 20*time.Millisecond)
	m.LogEvent(fullEvent()) // direct call must not raise
	m.Start()               // goroutine ticks into the panicking sink
	time.Sleep(100 * time.Millisecond)
	m.Stop() // must join cleanly
}

// ---------------------------------------------------------------- dashboard silence

// TestLogEvent_SilentWhileDashboardActive pins finding 9's monitor half:
// while the TUI dashboard owns the terminal, raw "EVENT ..." lines must
// NOT be printed over the alternate screen (server.go wires its
// dashboardTTY predicate through SetDashboardActive). Unwired (nil
// predicate) behavior is unchanged: every bus event writes one line.
func TestLogEvent_SilentWhileDashboardActive(t *testing.T) {
	store := populatedStore()
	bus := events.NewBus()
	buf := &syncBuffer{}
	m := New(store, bus, "", nil, buf, time.Hour)
	active := false
	m.SetDashboardActive(func() bool { return active })

	// Dashboard off: the event line is written (unchanged behavior).
	bus.Publish(fullEvent())
	if got := buf.String(); !strings.Contains(got, "EVENT ") {
		t.Errorf("dashboard inactive: buffer = %q, want an EVENT line", got)
	}

	// Dashboard on: publishes write NOTHING more to the monitor's writer.
	active = true
	before := buf.String()
	bus.Publish(events.Event{
		EventType: "agent_reply", Timestamp: ts, DeviceID: "cam_1",
		Transcription: str("lights on"),
	})
	if got := buf.String(); got != before {
		t.Errorf("dashboard active: monitor wrote %q over the dashboard, want silence",
			strings.TrimPrefix(got, before))
	}
}

// ---------------------------------------------------------------- integration

// TestMonitorOutputs_AllDesignDocSignals mirrors
// tests/integration/test_monitor_outputs.py::
// test_rendered_snapshot_carries_all_design_doc_signals: one rendered
// snapshot carries every required signal of a live pipeline.
func TestMonitorOutputs_AllDesignDocSignals(t *testing.T) {
	// Mirrors _full_pipeline_store.
	store := events.NewStore(50, 20, ts)
	store.SetComponentStatus("udp", "ok")
	store.SetComponentStatus("wakeword", "degraded")
	store.SetComponentStatus("stt", "ok")
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID: "cam_1", SourceKind: "udp", LastSeen: ts,
		AudioLevelDBFS: f64(-9.5), IngressOK: true, BufferDepthPackets: 3,
	})
	store.UpdateWakewordScore("Hey Jarvis", 0.91)
	store.AddError("probe timeout on 127.0.0.1:9899")
	store.AddEvent(events.Event{
		EventType: "wakeword_detected", Timestamp: ts, DeviceID: "cam_1",
		WakewordPhrase: str("Hey Jarvis"), WakewordScores: []float64{0.91},
	})
	store.AddEvent(events.Event{
		EventType: "speech_detected", Timestamp: ts, DeviceID: "cam_1",
		WakewordPhrase: str("Hey Jarvis"), WakewordScores: []float64{0.91},
		SpeakerID: str("speaker_a"), SpeakerConfidence: f64(0.906),
		Transcription: str("turn on the lights"),
		PositionShare: f64(0.5), Location: &[3]float64{1.0, 2.0, 0.0},
	})

	text := newMonitor(store, nil, "service_with_fallback", func() bool { return false }, &syncBuffer{}).RenderSnapshot()

	for _, want := range []string{
		// startup mode / config
		"STT Backend: mode=service_with_fallback service=unavailable",
		// degraded component
		"  wakeword: [!!] (degraded)",
		// device ingress
		"  cam_1 (udp) ingress=ok audio=-9.5 dBFS buffered=3 last_seen=12:00:00",
		// latest wakeword score (0.91*20 = 18.2 -> 18 '#')
		fmt.Sprintf("  Hey Jarvis: 0.91 [%s]", bar(18)),
		// latest speaker + confidence + transcript (0.906 renders as 0.91)
		"  Speaker: speaker_a (0.91)",
		"  Transcript: turn on the lights",
		// recent detections + errors
		"  Type: speech_detected",
		"  - 12:00:00 wakeword_detected device=cam_1 speaker=- transcript=-",
		"  - probe timeout on 127.0.0.1:9899",
	} {
		if !hasLine(text, want) {
			t.Errorf("snapshot missing %q:\n%s", want, text)
		}
	}
}

// TestBusSubscription_StreamsEventLines mirrors
// test_monitor_subscribed_to_bus_streams_events_and_renders_current_state:
// New registers exactly ONE subscription (its LogEvent method value), so
// each publish writes exactly one EVENT line, and the rendered snapshot
// reflects the freshly added event as latest.
func TestBusSubscription_StreamsEventLines(t *testing.T) {
	store := populatedStore()
	bus := events.NewBus()
	buf := &syncBuffer{}
	m := New(store, bus, "", nil, buf, time.Hour)

	b := events.Event{
		EventType: "speech_detected", Timestamp: ts, DeviceID: "cam_1",
		SpeakerID: str("speaker_b"), Transcription: str("stop the music"),
	}
	bus.Publish(fullEvent())
	bus.Publish(b)

	out := buf.String()
	want := "EVENT 12:00:00 speech_detected device=cam_1 speaker=speaker_b transcript=stop the music\n"
	if !strings.Contains(out, want) {
		t.Errorf("bus-driven output missing %q:\n%s", want, out)
	}
	if n := strings.Count(out, "EVENT "); n != 2 {
		t.Errorf("got %d EVENT lines for 2 publishes; New must subscribe exactly once", n)
	}

	// The bus-driven state reflects the latest detection once the store
	// has the event (the orchestrator adds before publishing).
	store.AddEvent(b)
	if text := m.RenderSnapshot(); !strings.Contains(text, "speaker_b") {
		t.Errorf("snapshot does not reflect the freshly added event as latest:\n%s", text)
	}
}
