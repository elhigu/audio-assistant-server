package wakeword

// Score-parity harness: replays each wakeword fixture through the Go Scorer
// window-by-window and compares every per-window score against the
// openwakeword oracle dump in testdata/parity_scores.json, produced by
//
//	.venv/bin/python scripts/dump_wakeword_scores.py
//
// from the REAL openwakeword Model (tests are skipped when the JSON or the
// model has not been staged). Fixed tolerance: |go - py| <= 0.02 per window
// (pinned by the plan; do NOT loosen). Trigger gates mirror the oracle e2e
// suite tests/e2e/test_wakeword_fixtures.py: both positive fixtures must
// trigger at threshold 0.5, speaker_b_negative_01 must never trigger, and
// the confusable negative (speaker_a_negative_01) is a recorded robustness
// signal without a gate.

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

const (
	// parityScoresRelPath is the oracle dump committed next to the tests.
	parityScoresRelPath = "testdata/parity_scores.json"

	// fixtureDirRelPath holds the canonical wakeword fixtures.
	fixtureDirRelPath = "../../test_assets/audio/wakeword"

	// wavHeaderLen is the canonical 44-byte WAV header every fixture in
	// test_assets/audio carries (pinned by tests/test_audio_fixture_format.py).
	wavHeaderLen = 44

	// parityTolerance is the per-window |go - python| bound fixed by the plan.
	parityTolerance = 0.02
)

// parityFixtureData is one fixture's oracle dump entry.
type parityFixtureData struct {
	Chunks []struct {
		Score float64 `json:"score"`
	} `json:"chunks"`
	MaxScore float64 `json:"max_score"`
}

// parityScores is the top-level shape of parity_scores.json.
type parityScores struct {
	Fixtures  map[string]parityFixtureData `json:"fixtures"`
	Threshold float64                      `json:"threshold"`
}

// fixtureNames are the four pinned wakeword fixtures.
var fixtureNames = []string{
	"speaker_a_positive_01",
	"speaker_a_negative_01",
	"speaker_b_positive_01",
	"speaker_b_negative_01",
}

// loadFixturePCM reads a fixture WAV and returns its raw PCM16LE payload,
// stripping the canonical 44-byte header.
func loadFixturePCM(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture %s: %v", path, err)
	}
	if len(raw) <= wavHeaderLen {
		t.Fatalf("fixture %s is %d bytes, want more than the %d-byte header", path, len(raw), wavHeaderLen)
	}
	pcm := raw[wavHeaderLen:]
	if len(pcm)%2 != 0 {
		t.Fatalf("fixture %s has odd-length PCM payload (%d bytes)", path, len(pcm))
	}
	return pcm
}

// TestParity_PythonOracleScores replays each fixture through the Go Scorer
// and asserts per-window score parity with the openwakeword oracle plus the
// trigger gates above.
func TestParity_PythonOracleScores(t *testing.T) {
	modelPath := requireWakewordModel(t)

	jsonPath, err := filepath.Abs(parityScoresRelPath)
	if err != nil {
		t.Fatalf("resolve parity JSON path: %v", err)
	}
	raw, err := os.ReadFile(jsonPath)
	if err != nil {
		t.Skipf("parity scores JSON not found at %s; run .venv/bin/python scripts/dump_wakeword_scores.py", jsonPath)
	}
	var ps parityScores
	if err := json.Unmarshal(raw, &ps); err != nil {
		t.Fatalf("parse %s: %v", jsonPath, err)
	}
	if ps.Threshold <= 0 || ps.Threshold > 1 {
		t.Fatalf("parity JSON threshold %v not in (0,1]", ps.Threshold)
	}
	for _, name := range fixtureNames {
		if _, ok := ps.Fixtures[name]; !ok {
			t.Errorf("parity JSON has no entry for fixture %q", name)
		}
	}

	// Deterministic order.
	names := append([]string(nil), fixtureNames...)
	sort.Strings(names)

	for _, name := range names {
		name := name
		data, ok := ps.Fixtures[name]
		if !ok {
			continue
		}
		t.Run(name, func(t *testing.T) {
			pcm := loadFixturePCM(t, filepath.Join(fixtureDirRelPath, name+".wav"))
			nWindows := len(pcm) / windowBytes
			if nWindows != len(data.Chunks) {
				t.Fatalf("fixture %s yields %d full %d-byte windows, oracle dump has %d chunks",
					name, nWindows, windowBytes, len(data.Chunks))
			}
			if nWindows == 0 {
				t.Fatalf("fixture %s produced no full windows", name)
			}

			// Cooldown 0.0 so every window above threshold can trigger, and a
			// fresh Scorer per fixture so no oracle state carries across
			// fixtures (the dump script uses a fresh Model per fixture too).
			s, err := New(modelPath, "Hey Jarvis", ps.Threshold, 0.0, nil)
			if err != nil {
				t.Fatalf("New(%s): %v", modelPath, err)
			}
			defer s.Close()

			worst := 0.0
			worstAt := -1
			goMax := 0.0
			triggeredAny := false
			for i := 0; i < nWindows; i++ {
				window := pcm[i*windowBytes : (i+1)*windowBytes]
				r, err := s.Process(window, "parity")
				if err != nil {
					t.Fatalf("Process %s window %d: %v", name, i, err)
				}
				pyScore := data.Chunks[i].Score
				delta := math.Abs(r.Score - pyScore)
				if delta > worst {
					worst, worstAt = delta, i
				}
				if delta > parityTolerance {
					t.Errorf("window %d: go=%.6f py=%.6f |delta|=%.6f exceeds parity tolerance %.2f",
						i, r.Score, pyScore, delta, parityTolerance)
				}
				if r.Score > goMax {
					goMax = r.Score
				}
				triggeredAny = triggeredAny || r.Triggered
			}

			if maxDelta := math.Abs(goMax - data.MaxScore); maxDelta > parityTolerance {
				t.Errorf("max score: go=%.6f py=%.6f |delta|=%.6f exceeds %.2f",
					goMax, data.MaxScore, maxDelta, parityTolerance)
			}

			switch {
			case strings.Contains(name, "positive"):
				if !triggeredAny {
					t.Errorf("positive fixture %s never triggered at threshold %v (max go score %.6f)",
						name, ps.Threshold, goMax)
				}
			case name == "speaker_b_negative_01":
				if triggeredAny {
					t.Errorf("speaker_b_negative_01 falsely triggered (max go score %.6f)", goMax)
				}
			default:
				// Confusable negative: robustness signal, no gate (oracle e2e).
				t.Logf("confusable negative %s: triggered=%v max_score=%.4f (no gate)", name, triggeredAny, goMax)
			}
			t.Logf("%s: %d windows, worst |go-py| = %.6f at window %d", name, nWindows, worst, worstAt)
		})
	}
}
