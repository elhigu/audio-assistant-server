package vad

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	// sileroModelRelPath is the canonical model location created by
	// scripts/fetch_models.sh. Tests run with the working directory set to
	// this package directory, so the repo root is two levels up.
	sileroModelRelPath = "../../models/vad/silero_vad.onnx"
	// speechFixtureRelPath is the pinned positive-speech WAV fixture.
	speechFixtureRelPath = "../../test_assets/audio/wakeword/speaker_a_positive_01.wav"
	// wavHeaderLen is the canonical 44-byte WAV header every fixture in
	// test_assets/audio carries (pinned by tests/test_audio_fixture_format.py).
	wavHeaderLen = 44

	sampleRate   = 16000
	chunkSamples = 512
)

// requireSileroModel returns the absolute path to the Silero VAD model,
// skipping the test with a clear message when the model has not been
// fetched yet.
func requireSileroModel(t *testing.T) string {
	t.Helper()
	path, err := filepath.Abs(sileroModelRelPath)
	if err != nil {
		t.Fatalf("resolve model path: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("Silero VAD model not found at %s; run scripts/fetch_models.sh", path)
	}
	return path
}

// loadFixturePCM reads the positive-speech fixture and returns its PCM
// samples as int16, stripping the canonical 44-byte WAV header.
func loadFixturePCM(t *testing.T) []int16 {
	t.Helper()
	path, err := filepath.Abs(speechFixtureRelPath)
	if err != nil {
		t.Fatalf("resolve fixture path: %v", err)
	}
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
	samples := make([]int16, len(pcm)/2)
	for i := range samples {
		samples[i] = int16(binary.LittleEndian.Uint16(pcm[i*2 : i*2+2]))
	}
	return samples
}

// chunkify splits samples into exactly-512-sample chunks, dropping a trailing
// partial chunk (Process requires exactly 512 samples per call).
func chunkify(samples []int16) [][]int16 {
	var chunks [][]int16
	for off := 0; off+chunkSamples <= len(samples); off += chunkSamples {
		chunks = append(chunks, samples[off:off+chunkSamples])
	}
	return chunks
}

// TestSilero_SpeechFixtureHighProbability feeds the positive-speech fixture
// through the VAD in 512-sample chunks and requires the mean probability over
// the middle 2 s of audio to exceed 0.5.
func TestSilero_SpeechFixtureHighProbability(t *testing.T) {
	modelPath := requireSileroModel(t)
	samples := loadFixturePCM(t)

	v, err := NewSilero(modelPath)
	if err != nil {
		t.Fatalf("NewSilero(%s): %v", modelPath, err)
	}
	defer v.Close()

	chunks := chunkify(samples)
	if len(chunks) == 0 {
		t.Fatalf("fixture produced no full 512-sample chunks (%d samples)", len(samples))
	}

	// Middle-2s window in sample indices, then map to chunk start indices.
	mid := len(samples) / 2
	lo := mid - sampleRate // 1 s before midpoint
	if lo < 0 {
		lo = 0
	}
	hi := mid + sampleRate // 1 s after midpoint
	if hi > len(samples) {
		hi = len(samples)
	}

	probs := make([]float32, 0, len(chunks))
	windowProbs := make([]float32, 0)
	for i, chunk := range chunks {
		p, err := v.Process(chunk)
		if err != nil {
			t.Fatalf("Process chunk %d: %v", i, err)
		}
		probs = append(probs, p)
		start := i * chunkSamples
		end := start + chunkSamples
		if start >= lo && end <= hi {
			windowProbs = append(windowProbs, p)
		}
	}
	if len(windowProbs) == 0 {
		t.Fatalf("middle-2s window [%d,%d) of %d samples overlaps no chunks", lo, hi, len(samples))
	}

	sum := float64(0)
	for _, p := range windowProbs {
		sum += float64(p)
	}
	mean := sum / float64(len(windowProbs))
	t.Logf("speech fixture: %d chunks, middle-2s mean prob = %.4f over %d chunks", len(chunks), mean, len(windowProbs))
	if mean <= 0.5 {
		t.Errorf("middle-2s mean speech probability = %.4f, want > 0.5", mean)
	}
	// Sanity: probabilities must be valid probabilities.
	for i, p := range probs {
		if p < 0 || p > 1 {
			t.Fatalf("chunk %d probability %f outside [0,1]", i, p)
		}
	}
}

// TestSilero_SilenceLowProbability feeds ~2 s of zero samples and requires
// every probability to stay below 0.1.
func TestSilero_SilenceLowProbability(t *testing.T) {
	modelPath := requireSileroModel(t)

	v, err := NewSilero(modelPath)
	if err != nil {
		t.Fatalf("NewSilero(%s): %v", modelPath, err)
	}
	defer v.Close()

	// 2 s of silence at 16 kHz = 32000 samples = 62.5 chunks; feed 63 full
	// zero chunks (last chunk zero-padded) so every Process call sees exactly
	// 512 samples.
	silence := make([]int16, 63*chunkSamples)
	maxProb := float32(0)
	for i := 0; i < 63; i++ {
		p, err := v.Process(silence[i*chunkSamples : (i+1)*chunkSamples])
		if err != nil {
			t.Fatalf("Process silence chunk %d: %v", i, err)
		}
		if p > maxProb {
			maxProb = p
		}
	}
	if !(maxProb < 0.1) {
		t.Errorf("max probability over 2 s of silence = %.4f, want < 0.1", maxProb)
	}
}

// TestSilero_ResetClearsState verifies the VAD is stateful: after processing
// speech, Reset clears the hidden state so reprocessing the same chunks
// reproduces the same probability pattern.
func TestSilero_ResetClearsState(t *testing.T) {
	modelPath := requireSileroModel(t)
	samples := loadFixturePCM(t)

	v, err := NewSilero(modelPath)
	if err != nil {
		t.Fatalf("NewSilero(%s): %v", modelPath, err)
	}
	defer v.Close()

	chunks := chunkify(samples)
	if len(chunks) < 20 {
		t.Fatalf("fixture produced only %d chunks, want >= 20 for this test", len(chunks))
	}
	use := chunks[:20]

	first := make([]float32, 0, len(use))
	for i, chunk := range use {
		p, err := v.Process(chunk)
		if err != nil {
			t.Fatalf("first-pass Process chunk %d: %v", i, err)
		}
		first = append(first, p)
	}

	v.Reset()

	second := make([]float32, 0, len(use))
	for i, chunk := range use {
		p, err := v.Process(chunk)
		if err != nil {
			t.Fatalf("second-pass Process chunk %d: %v", i, err)
		}
		second = append(second, p)
	}

	for i := range first {
		if math.Abs(float64(first[i]-second[i])) > 1e-6 {
			t.Fatalf("probability pattern diverged after Reset at chunk %d: first=%.6f second=%.6f", i, first[i], second[i])
		}
	}
}

// TestSilero_ProcessWrongSize_Errors verifies Process rejects chunk lengths
// other than exactly 512 samples.
func TestSilero_ProcessWrongSize_Errors(t *testing.T) {
	modelPath := requireSileroModel(t)

	v, err := NewSilero(modelPath)
	if err != nil {
		t.Fatalf("NewSilero(%s): %v", modelPath, err)
	}
	defer v.Close()

	if _, err := v.Process(make([]int16, chunkSamples-1)); err == nil {
		t.Error("Process(511 samples): want error, got nil")
	}
	if _, err := v.Process(make([]int16, chunkSamples+1)); err == nil {
		t.Error("Process(513 samples): want error, got nil")
	}
	if _, err := v.Process(make([]int16, 0)); err == nil {
		t.Error("Process(0 samples): want error, got nil")
	}
	if _, err := v.Process(make([]int16, chunkSamples)); err != nil {
		t.Errorf("Process(512 samples): unexpected error: %v", err)
	}
}

// TestNewSilero_MissingModel_Errors verifies a missing model file produces an
// error naming the path and pointing at scripts/fetch_models.sh.
func TestNewSilero_MissingModel_Errors(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does_not_exist", "silero_vad.onnx")
	_, err := NewSilero(missing)
	if err == nil {
		t.Fatalf("NewSilero(%s): want error for missing model, got nil", missing)
	}
	msg := err.Error()
	if !strings.Contains(msg, missing) {
		t.Errorf("error %q does not name the missing path %q", msg, missing)
	}
	if !strings.Contains(msg, "run scripts/fetch_models.sh") {
		t.Errorf("error %q does not mention \"run scripts/fetch_models.sh\"", msg)
	}
}
