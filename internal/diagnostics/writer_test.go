package diagnostics

import (
	"encoding/binary"
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/telemetry"
)

// writerFixture is the shared setup: a fixed clock, a real store with two
// events, one captured utterance (1 s of PCM16), one log line.
type writerFixture struct {
	root      string
	now       time.Time
	store     *events.Store
	capture   *Capture
	ring      *LogRing
	cfg       *config.Config
	trigAt    time.Time
	preAudio  []byte
	postAudio []byte
}

func newWriterFixture(t *testing.T) writerFixture {
	t.Helper()
	now := time.Date(2026, 12, 16, 14, 22, 33, 0, time.UTC)
	started := now.Add(-time.Hour)
	cfg := config.Defaults()
	store := events.NewStore(50, 20, started)
	trigAt := started.Add(time.Minute)
	for i, at := range []time.Time{trigAt, trigAt.Add(time.Minute)} {
		store.AddEvent(events.Event{
			EventType: "speech_detected",
			Timestamp: at,
			DeviceID:  "microphone",
			Metadata:  map[string]any{"seg": i + 1},
		})
	}
	cap := NewCapture(DefaultCaptureItems, DefaultCaptureBytes)
	pre := make([]byte, 16000)
	post := make([]byte, 16000)
	for i := range pre {
		pre[i] = byte(i)
		post[i] = byte(i + 1)
	}
	cap.Add(utt("microphone", trigAt, pre, post))
	ring := NewLogRing(100)
	ring.Add("debug line one")
	return writerFixture{
		root: t.TempDir(), now: now, store: store, capture: cap, ring: ring,
		cfg: cfg, trigAt: trigAt, preAudio: pre, postAudio: post,
	}
}

func (f writerFixture) options(rec *telemetry.Recorder) Options {
	return Options{
		Dir:       f.root,
		Cfg:       f.cfg,
		Store:     f.store,
		Telemetry: rec,
		Capture:   f.capture,
		LogRing:   f.ring,
		Now:       func() time.Time { return f.now },
	}
}

func readJSONFile(t *testing.T, path string) map[string]any {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("decode %s: %v", path, err)
	}
	return out
}

func TestWriter_AllFilesAndContents(t *testing.T) {
	f := newWriterFixture(t)
	rec := telemetry.NewRecorder()
	w := NewWriter(f.options(rec))
	res, err := w.Write()
	if err != nil {
		t.Fatalf("Write: %v", err)
	}

	// Directory: absolute, <UTC-stamp>-session under the root.
	wantDir := filepath.Join(f.root, "20261216-142233Z-session")
	if res.Dir != wantDir {
		t.Fatalf("res.Dir = %q, want %q", res.Dir, wantDir)
	}
	wantFiles := []string{
		"events.json", "state.json", "telemetry.json", "config.redacted.yaml",
		"debug.log",
		"audio/000_microphone_20261216T132333Z.wav",
		"versions.json", "manifest.json", "README.md",
	}
	if !slices.Equal(res.Files, wantFiles) {
		t.Fatalf("res.Files = %v, want %v", res.Files, wantFiles)
	}
	for _, rel := range res.Files {
		if _, err := os.Stat(filepath.Join(res.Dir, rel)); err != nil {
			t.Errorf("file %s missing: %v", rel, err)
		}
	}

	// events.json: chronological, 12-key contract per event.
	rawEvents, err := os.ReadFile(filepath.Join(res.Dir, "events.json"))
	if err != nil {
		t.Fatal(err)
	}
	var evs []map[string]any
	if err := json.Unmarshal(rawEvents, &evs); err != nil {
		t.Fatalf("events.json: %v", err)
	}
	if len(evs) != 2 {
		t.Fatalf("events.json has %d events, want 2", len(evs))
	}
	if !(evs[0]["metadata"].(map[string]any)["seg"] == float64(1) &&
		evs[1]["metadata"].(map[string]any)["seg"] == float64(2)) {
		t.Errorf("events not chronological: %v / %v", evs[0]["metadata"], evs[1]["metadata"])
	}
	wantKeys := []string{"event_type", "timestamp", "device_id", "wakeword_phrase",
		"wakeword_scores", "speaker_id", "speaker_confidence", "transcription",
		"position_share", "location", "error", "metadata"}
	var gotKeys []string
	for k := range evs[0] {
		gotKeys = append(gotKeys, k)
	}
	slices.Sort(gotKeys)
	slices.Sort(wantKeys)
	if !slices.Equal(gotKeys, wantKeys) {
		t.Errorf("event keys = %v, want the 12-key contract %v", gotKeys, wantKeys)
	}

	// state.json: started_at + the store snapshot.
	state := readJSONFile(t, filepath.Join(res.Dir, "state.json"))
	if state["started_at"] != events.FormatISO(f.now.Add(-time.Hour)) {
		t.Errorf("state started_at = %v", state["started_at"])
	}
	if devs, ok := state["devices"].([]any); !ok || len(devs) != 0 {
		t.Errorf("state devices = %v, want empty list", state["devices"])
	}

	// config.redacted.yaml parses and keeps the wake phrase.
	cfgRaw, err := os.ReadFile(filepath.Join(res.Dir, "config.redacted.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(cfgRaw), "Hey Jarvis") {
		t.Error("redacted config lost the wake phrase")
	}

	// debug.log: the ring, oldest first.
	logRaw, err := os.ReadFile(filepath.Join(res.Dir, "debug.log"))
	if err != nil {
		t.Fatal(err)
	}
	if string(logRaw) != "debug line one\n" {
		t.Errorf("debug.log = %q", string(logRaw))
	}

	// audio WAV: valid RIFF header, 16 kHz mono, payload = Pre+Post.
	wavPath := filepath.Join(res.Dir, "audio/000_microphone_20261216T132333Z.wav")
	wav, err := os.ReadFile(wavPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(wav[0:4]) != "RIFF" || string(wav[8:12]) != "WAVE" {
		t.Fatalf("not a RIFF/WAVE: %q", wav[0:12])
	}
	if got := binary.LittleEndian.Uint32(wav[4:8]); got != uint32(len(wav))-8 {
		t.Errorf("RIFF size = %d, want %d", got, uint32(len(wav))-8)
	}
	if got := binary.LittleEndian.Uint32(wav[24:28]); got != 16000 {
		t.Errorf("sample rate = %d, want 16000", got)
	}
	if got := binary.LittleEndian.Uint16(wav[22:24]); got != 1 {
		t.Errorf("channels = %d, want 1", got)
	}
	wantPCM := append(append([]byte{}, f.preAudio...), f.postAudio...)
	if !slices.Equal(wav[44:], wantPCM) {
		t.Errorf("WAV payload != Pre+Post (%d vs %d bytes)", len(wav[44:]), len(wantPCM))
	}

	// manifest.json: counts, telemetry flag, audio entry with correlation.
	man := readJSONFile(t, filepath.Join(res.Dir, "manifest.json"))
	if man["events_count"] != float64(2) || man["debug_lines"] != float64(1) || man["telemetry_included"] != true {
		t.Errorf("manifest counts/flag = %v/%v/%v", man["events_count"], man["debug_lines"], man["telemetry_included"])
	}
	if man["generated_at"] != events.FormatISO(f.now) {
		t.Errorf("manifest generated_at = %v", man["generated_at"])
	}
	aud, _ := man["audio"].([]any)
	if len(aud) != 1 {
		t.Fatalf("manifest audio = %v, want 1 entry", man["audio"])
	}
	entry := aud[0].(map[string]any)
	if entry["file"] != "audio/000_microphone_20261216T132333Z.wav" ||
		entry["device_id"] != "microphone" ||
		entry["triggered_at"] != events.FormatISO(f.trigAt) ||
		entry["finalized_by"] != "silence" {
		t.Errorf("manifest audio entry = %v", entry)
	}
	if entry["pcm_bytes"] != float64(32000) || entry["wav_bytes"] != float64(32044) {
		t.Errorf("manifest audio sizes = %v/%v, want 32000/32044", entry["pcm_bytes"], entry["wav_bytes"])
	}
	if entry["duration_seconds"] != float64(1) {
		t.Errorf("manifest duration = %v, want 1", entry["duration_seconds"])
	}

	// telemetry.json exists with the recorder wired.
	telem := readJSONFile(t, filepath.Join(res.Dir, "telemetry.json"))
	if _, ok := telem["snapshot"]; !ok {
		t.Error("telemetry.json missing snapshot")
	}

	// versions.json: the running toolchain.
	ver := readJSONFile(t, filepath.Join(res.Dir, "versions.json"))
	if ver["go_version"] == nil || ver["goos"] == nil {
		t.Errorf("versions.json = %v", ver)
	}

	// README.md exists and documents the correlation rule.
	readme, err := os.ReadFile(filepath.Join(res.Dir, "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(readme), "triggered_at") {
		t.Error("README missing the correlation rule")
	}
}

func TestWriter_TelemetryNilOmitsFile(t *testing.T) {
	f := newWriterFixture(t)
	w := NewWriter(f.options(nil))
	res, err := w.Write()
	if err != nil {
		t.Fatalf("Write: %v", err)
	}
	if slices.Contains(res.Files, "telemetry.json") {
		t.Errorf("telemetry.json written with nil recorder: %v", res.Files)
	}
	man := readJSONFile(t, filepath.Join(res.Dir, "manifest.json"))
	if man["telemetry_included"] != false {
		t.Errorf("manifest telemetry_included = %v, want false", man["telemetry_included"])
	}
}

func TestWriter_CollisionSuffix(t *testing.T) {
	f := newWriterFixture(t)
	w := NewWriter(f.options(nil))
	if _, err := w.Write(); err != nil {
		t.Fatalf("first Write: %v", err)
	}
	res2, err := w.Write()
	if err != nil {
		t.Fatalf("second Write: %v", err)
	}
	if want := filepath.Join(f.root, "20261216-142233Z-session-2"); res2.Dir != want {
		t.Errorf("collision dir = %q, want %q", res2.Dir, want)
	}
}

func TestWriter_FailureRemovesNothingAndErrors(t *testing.T) {
	f := newWriterFixture(t)
	// The root path is a regular file: Mkdir fails (ENOTDIR), Write must
	// error and leave the filesystem untouched.
	blocker := filepath.Join(t.TempDir(), "blocker")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	f.root = blocker
	w := NewWriter(f.options(nil))
	if _, err := w.Write(); err == nil {
		t.Fatal("Write with a file-as-root returned nil error")
	} else if !strings.Contains(err.Error(), "diagnostics:") {
		t.Errorf("error = %q, want a diagnostics-prefixed wrap", err)
	}
	if _, err := os.Stat(blocker); err != nil {
		t.Errorf("blocker file removed: %v", err)
	}
}

func TestWriter_MissingDeps(t *testing.T) {
	f := newWriterFixture(t)
	w := NewWriter(Options{Dir: f.root, Store: f.store})
	if _, err := w.Write(); err == nil {
		t.Error("Write without config returned nil error")
	}
}

// captureLogs swaps the process-default slog logger for a buffer for the
// duration of the test (restored on cleanup) and returns the buffer —
// the same swap pattern as logring_test.go.
func captureLogs(t *testing.T) *strings.Builder {
	t.Helper()
	prev := slog.Default()
	var buf strings.Builder
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })
	return &buf
}

// The write observability envelope: every trigger logs INFO BEFORE the
// write, INFO with the absolute dir on success, WARN with the error on
// failure — so neither outcome is ever silent (the TUI toast alone dies
// with diagTTL).
func TestWriter_WriteLogsTriggerAndOutcome(t *testing.T) {
	buf := captureLogs(t)
	f := newWriterFixture(t)
	w := NewWriter(f.options(nil))
	res, err := w.Write()
	if err != nil {
		t.Fatalf("Write: %v", err)
	}
	out := buf.String()
	if !strings.Contains(out, "diagnostics write triggered") {
		t.Errorf("trigger log missing in:\n%s", out)
	}
	if !strings.Contains(out, "diagnostics bundle written") || !strings.Contains(out, res.Dir) {
		t.Errorf("success log (carrying the dir %q) missing in:\n%s", res.Dir, out)
	}
}

func TestWriter_WriteFailureLogsWarn(t *testing.T) {
	buf := captureLogs(t)
	f := newWriterFixture(t)
	// The root path is a regular file: Mkdir fails (ENOTDIR) — the
	// failure must surface as a WARN carrying the error text.
	blocker := filepath.Join(t.TempDir(), "blocker")
	if err := os.WriteFile(blocker, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	f.root = blocker
	w := NewWriter(f.options(nil))
	if _, err := w.Write(); err == nil {
		t.Fatal("Write with a file-as-root returned nil error")
	}
	out := buf.String()
	if !strings.Contains(out, "diagnostics write triggered") {
		t.Errorf("trigger log missing on the failure path in:\n%s", out)
	}
	if !strings.Contains(out, "diagnostics write failed") || !strings.Contains(out, "diagnostics:") {
		t.Errorf("failure WARN (carrying the wrapped error) missing in:\n%s", out)
	}
}

// Root resolves the configured Dir (default included) to an ABSOLUTE
// path — Build logs it once at startup so the owner knows where bundles
// land even though the default is CWD-relative.
func TestWriter_RootResolvesAbsolute(t *testing.T) {
	if got := NewWriter(Options{}).Root(); !filepath.IsAbs(got) || !strings.HasSuffix(got, "/diagnostics") {
		t.Errorf("default Root() = %q, want an absolute path ending in /diagnostics", got)
	}
	if got := NewWriter(Options{Dir: "/var/tmp/diag-root"}).Root(); got != "/var/tmp/diag-root" {
		t.Errorf("Root() = %q, want /var/tmp/diag-root", got)
	}
}

func TestSanitizeDevice(t *testing.T) {
	if got := sanitizeDevice("udp:127.0.0.1:5555"); got != "udp_127.0.0.1_5555" {
		t.Errorf("sanitizeDevice = %q", got)
	}
	if got := sanitizeDevice(""); got != "device" {
		t.Errorf("empty sanitizeDevice = %q, want device", got)
	}
	if got := sanitizeDevice("mic-1.a_b"); got != "mic-1.a_b" {
		t.Errorf("safe id changed: %q", got)
	}
}

// The field failure (2026-12-16): the bundle root did not exist under the
// server CWD and os.Mkdir on the leaf failed with ENOENT — the write died
// before composing anything. A missing ROOT (any depth) must be created;
// the leaf Mkdir keeps its ErrExist collision semantics (two bundles in the
// same second never share a dir), so the fix is MkdirAll on the root only.
func TestWriter_MissingRootParentsAreCreated(t *testing.T) {
	f := newWriterFixture(t)
	opts := f.options(nil)
	opts.Dir = filepath.Join(f.root, "nested", "deep", "diagnostics")
	w := NewWriter(opts)
	res, err := w.Write()
	if err != nil {
		t.Fatalf("Write with missing root parents: %v", err)
	}
	if _, err := os.Stat(res.Dir); err != nil {
		t.Fatalf("bundle dir %q not on disk: %v", res.Dir, err)
	}
	if !strings.HasPrefix(res.Dir, opts.Dir) {
		t.Errorf("bundle dir %q not under root %q", res.Dir, opts.Dir)
	}
}
