// Package diagnostics writes session diagnostics bundles: the newest
// captured utterance audio (WAV), the bounded debug-log ring, the event
// history, the store state, the telemetry snapshot, the redacted config,
// and the build identity — everything needed to debug a misbehaving
// session after the fact. The writer is triggered from the TUI ('d' key)
// and POST /api/diagnostics/write; both share one serialized Writer.
package diagnostics

import (
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/stt"
	"audioserver/internal/telemetry"
)

// Options wires the writer. Dir is the bundle ROOT (default "diagnostics",
// CWD-relative by convention); Cfg and Store are required; Telemetry,
// Capture and LogRing are optional (a nil one omits its file and the
// manifest flags it). Now pins the clock for tests (nil → time.Now).
type Options struct {
	Dir       string
	Cfg       *config.Config
	Store     *events.Store
	Telemetry *telemetry.Recorder
	Capture   *Capture
	LogRing   *LogRing
	Now       func() time.Time
}

// Result is what the trigger surfaces (TUI toast, HTTP 200 body) report:
// the absolute bundle directory and the file names written into it
// (repo-agnostic, slash-separated).
type Result struct {
	Dir   string   `json:"dir"`
	Files []string `json:"files"`
}

// Writer composes one bundle per Write call. A single-flight mutex
// serializes concurrent triggers (TUI key + HTTP POST), and the
// same-second collision suffixes keep two bundles from ever sharing a
// directory.
type Writer struct {
	opts Options
	mu   sync.Mutex
}

// NewWriter applies the defaults (Dir "" → "diagnostics", Now nil →
// time.Now) and returns the writer.
func NewWriter(opts Options) *Writer {
	if opts.Dir == "" {
		opts.Dir = "diagnostics"
	}
	if opts.Now == nil {
		opts.Now = time.Now
	}
	return &Writer{opts: opts}
}

// Root returns the resolved bundle ROOT as an absolute path (the
// NewWriter default applied, resolved against the current working
// directory). Logged once at startup so the owner always knows where
// bundles land.
func (w *Writer) Root() string {
	if abs, err := filepath.Abs(w.opts.Dir); err == nil {
		return abs
	}
	return w.opts.Dir
}

// Write produces one bundle directory under the root and fills it. Any
// error removes the half-written directory and returns a wrapped,
// body-free error. Every trigger logs: INFO before the write (so a
// triggered-but-never-finished write is visible), INFO with the dir on
// success (as today), WARN with the error on failure — a failed write
// is never silent (the TUI toast alone dies with diagTTL).
func (w *Writer) Write() (Result, error) {
	w.mu.Lock()
	defer w.mu.Unlock()

	slog.Info("diagnostics write triggered", "root", w.Root())
	res, err := w.write()
	if err != nil {
		slog.Warn("diagnostics write failed", "error", err)
		return Result{}, err
	}
	return res, nil
}

// write is the unlocked Write body; Write owns the logging envelope.
func (w *Writer) write() (Result, error) {
	if w.opts.Cfg == nil || w.opts.Store == nil {
		return Result{}, errors.New("diagnostics: config and store are required")
	}
	now := w.opts.Now()
	dir, err := w.mkdirSession(now)
	if err != nil {
		return Result{}, err
	}
	abs := dir
	if a, aErr := filepath.Abs(dir); aErr == nil {
		abs = a
	}

	files, err := w.compose(dir, now)
	if err != nil {
		_ = os.RemoveAll(dir)
		return Result{}, err
	}
	slog.Info("diagnostics bundle written", "dir", abs)
	return Result{Dir: abs, Files: files}, nil
}

// mkdirSession creates <root>/<UTC-stamp>-session (suffixing -2, -3, …
// on same-second collisions) and returns its path.
func (w *Writer) mkdirSession(now time.Time) (string, error) {
	// The root may not exist under the server CWD (field failure
	// 2026-12-16: ENOENT on the leaf Mkdir). Create it at any depth;
	// the LEAF stays os.Mkdir so the ErrExist collision suffix below
	// keeps working (MkdirAll on an existing dir returns nil and would
	// silently share same-second bundles).
	if err := os.MkdirAll(w.opts.Dir, 0o755); err != nil {
		return "", fmt.Errorf("diagnostics: create bundle root: %w", err)
	}
	base := now.UTC().Format("20060102-150405Z") + "-session"
	for i := 0; ; i++ {
		name := base
		if i > 0 {
			name = fmt.Sprintf("%s-%d", base, i+1)
		}
		dir := filepath.Join(w.opts.Dir, name)
		err := os.Mkdir(dir, 0o755)
		if err == nil {
			return dir, nil
		}
		if !errors.Is(err, os.ErrExist) {
			return "", fmt.Errorf("diagnostics: create bundle dir: %w", err)
		}
	}
}

// compose writes every bundle file into dir and returns the relative
// file list (deterministic order).
func (w *Writer) compose(dir string, now time.Time) ([]string, error) {
	var files []string
	add := func(rel string) { files = append(files, rel) }

	// events.json — the FULL store history, chronological (the store's own
	// bound is the only truncation), each event through the 12-key
	// MarshalJSON contract.
	recent := w.opts.Store.RecentEventsNewestFirst(0)
	chrono := make([]events.Event, 0, len(recent))
	for i := len(recent) - 1; i >= 0; i-- {
		chrono = append(chrono, recent[i])
	}
	if err := writeFile(dir, "events.json", mustIndent(chrono)); err != nil {
		return nil, err
	}
	add("events.json")

	// state.json — the store snapshot: devices (the API's snake_case
	// shape), components, scores, errors, last detection, start time.
	state := map[string]any{
		"started_at":     events.FormatISO(w.opts.Store.StartedAt),
		"devices":        stateDevices(w.opts.Store.Devices()),
		"components":     w.opts.Store.ComponentStatus(),
		"scores":         w.opts.Store.WakewordScoreboard(),
		"recent_errors":  w.opts.Store.RecentErrors(),
		"last_detection": w.opts.Store.LastDetection(),
	}
	if err := writeFile(dir, "state.json", mustIndent(state)); err != nil {
		return nil, err
	}
	add("state.json")

	// telemetry.json — omitted (and manifest-flagged) when the recorder
	// is nil (streaming off).
	telemetryIncluded := false
	if w.opts.Telemetry != nil {
		payload := map[string]any{
			"snapshot": w.opts.Telemetry.Snapshot(),
			"speak":    w.opts.Telemetry.SpeakCounters(),
		}
		if err := writeFile(dir, "telemetry.json", mustIndent(payload)); err != nil {
			return nil, err
		}
		add("telemetry.json")
		telemetryIncluded = true
	}

	// config.redacted.yaml — the full config with secret-looking keys
	// redacted (defense-in-depth; Config holds no secrets by design).
	redacted, err := RedactConfig(w.opts.Cfg)
	if err != nil {
		return nil, err
	}
	if err := writeFile(dir, "config.redacted.yaml", redacted); err != nil {
		return nil, err
	}
	add("config.redacted.yaml")

	// debug.log — the log ring, oldest first.
	var logLines []string
	if w.opts.LogRing != nil {
		logLines = w.opts.LogRing.Lines()
	}
	var logBuf strings.Builder
	for _, l := range logLines {
		logBuf.WriteString(l)
		logBuf.WriteByte('\n')
	}
	if err := writeFile(dir, "debug.log", []byte(logBuf.String())); err != nil {
		return nil, err
	}
	add("debug.log")

	// audio/*.wav — the captured utterances, oldest first, each the full
	// PCM16 16 kHz mono utterance (pre-roll + post-trigger) in a RIFF
	// wrapper. The manifest entry per file carries the correlation keys.
	audioEntries, err := w.writeAudio(dir)
	if err != nil {
		return nil, err
	}
	for _, e := range audioEntries {
		add(e.File)
	}

	// versions.json — build/runtime identity.
	versions := Collect(w.opts.Store, now)
	if err := writeFile(dir, "versions.json", mustIndent(versions)); err != nil {
		return nil, err
	}
	add("versions.json")

	// manifest.json — the bundle's table of contents.
	manifest := map[string]any{
		"generated_at":       events.FormatISO(now),
		"server_started_at":  versions.ServerStartedAt,
		"uptime_seconds":     versions.UptimeSeconds,
		"events_count":       len(chrono),
		"debug_lines":        len(logLines),
		"telemetry_included": telemetryIncluded,
		"audio":              audioEntries,
	}
	if err := writeFile(dir, "manifest.json", mustIndent(manifest)); err != nil {
		return nil, err
	}
	add("manifest.json")

	// README.md — last, so it can describe the finished bundle.
	if err := writeFile(dir, "README.md", []byte(readmeText())); err != nil {
		return nil, err
	}
	add("README.md")
	return files, nil
}

// audioManifestEntry is one bundle audio file and its correlation keys.
type audioManifestEntry struct {
	File            string  `json:"file"`
	DeviceID        string  `json:"device_id"`
	TriggeredAt     string  `json:"triggered_at"`
	FinalizedBy     string  `json:"finalized_by"`
	PCMBytes        int     `json:"pcm_bytes"`
	WAVBytes        int     `json:"wav_bytes"`
	DurationSeconds float64 `json:"duration_seconds"`
}

// writeAudio writes every captured utterance as
// audio/%03d_<device>_<stamp>.wav (device sanitized, sequence oldest
// first) and returns the manifest entries.
func (w *Writer) writeAudio(dir string) ([]audioManifestEntry, error) {
	if w.opts.Capture == nil {
		return nil, nil
	}
	items := w.opts.Capture.Snapshot()
	entries := make([]audioManifestEntry, 0, len(items))
	for i, it := range items {
		pcm := make([]byte, 0, len(it.PreAudio)+len(it.PostAudio))
		pcm = append(pcm, it.PreAudio...)
		pcm = append(pcm, it.PostAudio...)
		wav := stt.PCM16ToWAV(pcm, 16000, 1)
		name := fmt.Sprintf("audio/%03d_%s_%s.wav", i, sanitizeDevice(it.DeviceID),
			it.TriggeredAt.UTC().Format("20060102T150405Z"))
		if err := writeFile(dir, name, wav); err != nil {
			return nil, err
		}
		entries = append(entries, audioManifestEntry{
			File:            name,
			DeviceID:        it.DeviceID,
			TriggeredAt:     events.FormatISO(it.TriggeredAt),
			FinalizedBy:     it.FinalizedBy,
			PCMBytes:        len(pcm),
			WAVBytes:        len(wav),
			DurationSeconds: math.Round(float64(len(pcm))/(16000*2)*1000) / 1000,
		})
	}
	return entries, nil
}

var deviceBadRe = regexp.MustCompile(`[^A-Za-z0-9._-]`)

// sanitizeDevice makes a device id filename-safe (UDP ids carry colons
// and dots from addresses; slashes could never appear but are covered).
func sanitizeDevice(id string) string {
	if id == "" {
		return "device"
	}
	return deviceBadRe.ReplaceAllString(id, "_")
}

func writeFile(dir, rel string, data []byte) error {
	path := filepath.Join(dir, filepath.FromSlash(rel))
	if d := filepath.Dir(path); d != dir {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return fmt.Errorf("diagnostics: create %s: %w", filepath.Dir(rel), err)
		}
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("diagnostics: write %s: %w", rel, err)
	}
	return nil
}

// mustIndent marshals v indented; the shapes are fixed (events, maps,
// Versions), so failure is unreachable — a non-nil error would already
// have failed an earlier marshal of the same data.
func mustIndent(v any) []byte {
	out, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		// Unreachable for the fixed shapes; degrade to the compact form
		// rather than losing the bundle.
		compact, cErr := json.Marshal(v)
		if cErr != nil {
			return []byte("{}")
		}
		return compact
	}
	return out
}

// stateDevices renders the store's device statuses in the API's
// snake_case wire shape (last_seen through FormatISO).
func stateDevices(devs []events.DeviceStatus) []map[string]any {
	out := make([]map[string]any, 0, len(devs))
	for _, d := range devs {
		out = append(out, map[string]any{
			"device_id":            d.DeviceID,
			"source_kind":          d.SourceKind,
			"last_seen":            events.FormatISO(d.LastSeen),
			"audio_level_dbfs":     d.AudioLevelDBFS,
			"ingress_ok":           d.IngressOK,
			"buffer_depth_packets": d.BufferDepthPackets,
		})
	}
	return out
}

func readmeText() string {
	return `# Session diagnostics bundle

Written on demand (TUI 'd' key, POST /api/diagnostics/write) from the
running server's in-memory state. Nothing here is captured to disk before
the trigger — the audio ring holds the newest captured utterances and the
log ring the newest debug lines, both bounded (see the bounds below).

## Contents

- manifest.json — table of contents: generation/start/uptime, counts, and
  one entry per audio file with its correlation keys.
- events.json — the full event history (chronological), each event in the
  12-key wire contract.
- state.json — device statuses, component statuses, wakeword scoreboard,
  recent errors, last detection, start time.
- telemetry.json — the Hermes streaming telemetry snapshot + speak-back
  counters (absent when streaming is off; manifest flags it).
- config.redacted.yaml — the server config with secret-looking keys
  redacted (the config holds no secret values by design; redaction is
  defense-in-depth).
- debug.log — the bounded log ring (debug level and up), oldest first.
- audio/*.wav — the captured utterance audio: 16 kHz mono PCM16 in a RIFF
  wrapper, one file per utterance, oldest first, named
  <seq>_<device>_<trigger stamp>.wav.
- versions.json — Go version, OS/arch, module, VCS revision, server
  start/uptime.

## Correlating audio with events

Each audio file's manifest entry (device_id + triggered_at, ISO format)
matches the speech_detected event whose metadata carries the same
triggered_at (events.FormatISO of the utterance close) and device_id. The
transcript of that event is what the LLM saw for this audio.

## Bounds

- Audio ring: newest 10 utterances AND 32 MiB total (evict-oldest-first).
  A worst-case 120 s monologue is ~3.8 MB, so a full bundle approaches
  32 MiB + JSON.
- Log ring: newest 4000 lines.
- Event history: the store's own recent_events_max bound.
`
}
