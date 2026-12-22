package server

// Diagnostics wiring tests: Build creates the log ring, the utterance
// audio ring and the bundle writer, and POST /api/diagnostics/write
// serves the bundle through the wired seam. (The Capture hook itself is
// proven at the orchestrator level — orchestrator_capture_test.go.)

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/endpoint"
)

func TestBuild_WiresDiagnosticsSeams(t *testing.T) {
	srv := newServer(t, nil)
	if srv.logRing == nil {
		t.Error("Build left logRing nil")
	}
	if srv.diagCapture == nil {
		t.Error("Build left diagCapture nil")
	}
	if srv.diagWriter == nil {
		t.Error("Build left diagWriter nil")
	}
	// The writer resolves its bundle root to an ABSOLUTE path (Build
	// logs it at startup — the default is CWD-relative).
	if got := srv.diagWriter.Root(); !filepath.IsAbs(got) {
		t.Errorf("diagWriter.Root() = %q, want an absolute path", got)
	}
}

func TestDiagnosticsWriteEndpointBuildsBundle(t *testing.T) {
	root := t.TempDir()
	srv := newServer(t, func(cfg *config.Config) { cfg.Diagnostics.Dir = root })

	// Seed the audio ring through the wired seam (the orchestrator's
	// Capture hook calls the same Add).
	srv.diagCapture.Add(&endpoint.Utterance{
		DeviceID:    "microphone",
		TriggeredAt: time.Now(),
		FinalizedBy: "silence",
		PreAudio:    []byte{1, 2},
		PostAudio:   []byte{3, 4},
	})

	status, body := postJSON(t, srv, "/api/diagnostics/write")
	if status != 200 {
		t.Fatalf("status = %d, want 200 (body %v)", status, body)
	}
	dir, _ := body["dir"].(string)
	if !strings.HasPrefix(dir, root) {
		t.Errorf("dir = %q, want under %q", dir, root)
	}
	files, _ := body["files"].([]any)
	var names []string
	for _, f := range files {
		names = append(names, f.(string))
	}
	for _, want := range []string{"events.json", "state.json", "config.redacted.yaml",
		"debug.log", "versions.json", "manifest.json", "README.md"} {
		found := false
		for _, n := range names {
			if n == want {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("file %s missing from %v", want, names)
		}
	}
	// The seeded utterance produced exactly one WAV with the expected name
	// shape, and it exists on disk.
	var wavs []string
	for _, n := range names {
		if strings.HasPrefix(n, "audio/000_microphone_") && strings.HasSuffix(n, ".wav") {
			wavs = append(wavs, n)
		}
	}
	if len(wavs) != 1 {
		t.Fatalf("audio WAVs = %v, want exactly one 000_microphone_*.wav", names)
	}
	if _, err := os.Stat(filepath.Join(dir, wavs[0])); err != nil {
		t.Errorf("WAV %s missing on disk: %v", wavs[0], err)
	}
}
