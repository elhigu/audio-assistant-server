package wakeword

// Unit tests for the wakeword Scorer that do not require ML: the per-device
// scoring seam (deviceScorer) is faked so windowing, isolation, cooldown and
// validation semantics are tested deterministically. These mirror the Python
// oracle tests in tests/unit/test_wakeword.py (buffered 80 ms windows,
// per-device model instances, cooldown that survives reset(), (0,1] threshold
// and >=0 cooldown validation, lazy load on first scored chunk).
//
// The real-model tests (score range, missing-model error) skip cleanly when
// the model has not been fetched.

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

const (
	// wakewordModelRelPath is the canonical model location created by
	// scripts/fetch_models.sh. Tests run with the working directory set to
	// this package directory, so the repo root is two levels up.
	wakewordModelRelPath = "../../models/wakeword/hey_jarvis_v0.1.onnx"

	// testPhrase is the wake phrase used by the fake-seam tests.
	testPhrase = "Hey Jarvis"
)

// silenceWindow is one 80 ms window of digital silence as PCM16LE bytes.
var silenceWindow = make([]byte, windowBytes)

// requireWakewordModel returns the absolute path to the hey_jarvis model,
// skipping the test with a clear message when the model has not been staged.
func requireWakewordModel(t *testing.T) string {
	t.Helper()
	path, err := filepath.Abs(wakewordModelRelPath)
	if err != nil {
		t.Fatalf("resolve model path: %v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("wakeword model not found at %s; run scripts/fetch_models.sh", path)
	}
	return path
}

// ---------------------------------------------------------------------------
// Fake deviceScorer seam
// ---------------------------------------------------------------------------

// fakeScorer is a scripted deviceScorer: it records every scored window and
// replays a fixed list of scores (falling back to def once exhausted).
type fakeScorer struct {
	mu      sync.Mutex
	scores  []float64
	calls   int
	resets  int
	last    []int16
	windows [][]int16 // every scored window, in order
	def     float64
}

func (f *fakeScorer) Score(window []int16) (float64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	i := f.calls
	f.calls++
	f.last = append([]int16(nil), window...)
	f.windows = append(f.windows, append([]int16(nil), window...))
	if i < len(f.scores) {
		return f.scores[i], nil
	}
	return f.def, nil
}

func (f *fakeScorer) recordedWindows() [][]int16 {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([][]int16(nil), f.windows...)
}

func (f *fakeScorer) ResetPredictionBuffer() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.resets++
}

func (f *fakeScorer) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

func (f *fakeScorer) resetCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.resets
}

// patternBytes returns n bytes of a deterministic content pattern: byte i is
// byte(i % 251). Used to prove scored windows carry the original audio in
// order (regression for the buffer-aliasing corruption bug).
func patternBytes(n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte(i % 251)
	}
	return out
}

// decodeWindow interprets an even-length PCM16LE byte slice as int16 samples.
func decodeWindow(pcm []byte) []int16 {
	samples := make([]int16, len(pcm)/2)
	for i := range samples {
		samples[i] = int16(binary.LittleEndian.Uint16(pcm[i*2 : i*2+2]))
	}
	return samples
}

// sameSamples reports whether two recorded windows are identical.
func sameSamples(a, b []int16) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// fixedClock returns a clock closure over a mutable seconds value, mirroring
// the oracle tests' `now = [1000.0]` fake clock.
func fixedClock(now *float64) func() time.Time {
	base := time.Unix(0, 0).UTC()
	return func() time.Time {
		return base.Add(time.Duration(*now * float64(time.Second)))
	}
}

// deviceFactory returns a factory handing out the given pre-built fake for
// each device id (mirroring the oracle's per-device _ensure_model) and
// counting how many device scorers were constructed.
func deviceFactory(scorers map[string]deviceScorer) (scorerFactory, *int) {
	builds := new(int)
	return func(deviceID string) (deviceScorer, error) {
		*builds++
		if sc, ok := scorers[deviceID]; ok {
			return sc, nil
		}
		return &fakeScorer{}, nil
	}, builds
}

// ---------------------------------------------------------------------------
// Windowing
// ---------------------------------------------------------------------------

// TestWindowing_BuffersUntilFullWindow pins the oracle windowing contract:
// sub-chunk input is retained, nothing is scored until a full 2560-byte
// (1280-sample, 80 ms) window accumulates, and then exactly one window is
// scored per accumulated 2560 bytes.
func TestWindowing_BuffersUntilFullWindow(t *testing.T) {
	fake := &fakeScorer{scores: []float64{0.42}, def: 0.42}
	factory, builds := deviceFactory(map[string]deviceScorer{"dev": fake})
	now := 1000.0
	s, err := newScorer(testPhrase, 0.5, 2.0, fixedClock(&now), factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}

	// 1000 bytes: below one window -> buffered, no model load, no score.
	r, err := s.Process(make([]byte, 1000), "dev")
	if err != nil {
		t.Fatalf("Process(1000 B): %v", err)
	}
	if r.Score != 0.0 {
		t.Errorf("score after 1000 B = %v, want 0.0 (nothing inferred yet)", r.Score)
	}
	if r.Triggered {
		t.Error("triggered after 1000 B, want false")
	}
	if fake.callCount() != 0 {
		t.Errorf("scorer called %d times after 1000 B, want 0", fake.callCount())
	}
	if *builds != 0 {
		t.Errorf("model constructed %d times after 1000 B, want 0 (lazy load on first scored chunk)", *builds)
	}

	// 1560 bytes complete the 2560-byte window: exactly one scored window of
	// 1280 samples holding all buffered bytes in order.
	r, err = s.Process(make([]byte, 1560), "dev")
	if err != nil {
		t.Fatalf("Process(1560 B): %v", err)
	}
	if fake.callCount() != 1 {
		t.Fatalf("scorer called %d times after 2560 B total, want 1", fake.callCount())
	}
	if len(fake.last) != windowSamples {
		t.Errorf("scored window holds %d samples, want %d", len(fake.last), windowSamples)
	}
	if r.Score != 0.42 {
		t.Errorf("score after first full window = %v, want 0.42", r.Score)
	}
	if r.Phrase != testPhrase {
		t.Errorf("result phrase = %q, want %q", r.Phrase, testPhrase)
	}
	if got := s.CurrentScore("dev"); got != 0.42 {
		t.Errorf("CurrentScore = %v, want 0.42", got)
	}

	// Sub-chunk retention across three calls: 853 + 853 = 1706 B (no score),
	// then 854 B completes a second window.
	before := fake.callCount()
	if _, err := s.Process(make([]byte, 853), "dev"); err != nil {
		t.Fatalf("Process(853 B): %v", err)
	}
	if _, err := s.Process(make([]byte, 853), "dev"); err != nil {
		t.Fatalf("Process(853 B): %v", err)
	}
	if fake.callCount() != before {
		t.Errorf("scorer called after 1706 B retained, want no new calls")
	}
	if _, err := s.Process(make([]byte, 854), "dev"); err != nil {
		t.Fatalf("Process(854 B): %v", err)
	}
	if fake.callCount() != before+1 {
		t.Errorf("scorer called %d times after 853+853+854 B, want %d", fake.callCount(), before+1)
	}

	// Odd-length input is retained at byte granularity: 1 leftover byte +
	// 2559 new bytes completes exactly one more window.
	if _, err := s.Process([]byte{0x01}, "dev"); err != nil {
		t.Fatalf("Process(1 B): %v", err)
	}
	before = fake.callCount()
	if _, err := s.Process(make([]byte, 2559), "dev"); err != nil {
		t.Fatalf("Process(2559 B): %v", err)
	}
	if fake.callCount() != before+1 {
		t.Errorf("scorer called %d times after 1+2559 B, want %d", fake.callCount(), before+1)
	}
}

// TestWindowing_MultipleWindowsInOneCall scores every full window buffered by
// a single oversized Process call (the oracle loops while the buffer holds at
// least one window), and asserts each scored window carries its own original
// bytes in order — regression for the in-place retention corrupting the
// window being decoded.
func TestWindowing_MultipleWindowsInOneCall(t *testing.T) {
	fake := &fakeScorer{def: 0.1}
	factory, _ := deviceFactory(map[string]deviceScorer{"dev": fake})
	s, err := newScorer(testPhrase, 0.5, 2.0, nil, factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}
	pcm := patternBytes(3*windowBytes + 17)
	r, err := s.Process(pcm, "dev")
	if err != nil {
		t.Fatalf("Process(3 windows + 17 B): %v", err)
	}
	if fake.callCount() != 3 {
		t.Errorf("scorer called %d times for 3 full windows, want 3", fake.callCount())
	}
	if r.Score != 0.1 {
		t.Errorf("score = %v, want latest window score 0.1", r.Score)
	}
	windows := fake.recordedWindows()
	if len(windows) != 3 {
		t.Fatalf("recorded %d windows, want 3", len(windows))
	}
	for w := range windows {
		want := decodeWindow(pcm[w*windowBytes : (w+1)*windowBytes])
		if !sameSamples(windows[w], want) {
			t.Errorf("window %d content corrupted by buffer retention: got first sample %d (of %d), want %d",
				w, firstOrZero(windows[w]), len(windows[w]), want[0])
		}
	}
}

// TestWindowing_PatternedBytes_DecodedBeforeRetention feeds patterned bytes
// split as 1000 B + 1560 B (a remainder at window-consumption time) and
// requires the single scored window to equal the original first 2560 pattern
// bytes decoded as PCM16LE, in order.
func TestWindowing_PatternedBytes_DecodedBeforeRetention(t *testing.T) {
	fake := &fakeScorer{def: 0.42}
	factory, _ := deviceFactory(map[string]deviceScorer{"dev": fake})
	s, err := newScorer(testPhrase, 0.5, 2.0, nil, factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}

	pcm := patternBytes(windowBytes)
	if _, err := s.Process(pcm[:1000], "dev"); err != nil {
		t.Fatalf("Process(1000 B): %v", err)
	}
	r, err := s.Process(pcm[1000:], "dev")
	if err != nil {
		t.Fatalf("Process(1560 B): %v", err)
	}
	if fake.callCount() != 1 {
		t.Fatalf("scorer called %d times, want 1", fake.callCount())
	}
	if r.Score != 0.42 {
		t.Errorf("score = %v, want 0.42", r.Score)
	}
	want := decodeWindow(pcm)
	if got := fake.last; !sameSamples(got, want) {
		t.Errorf("scored window does not match the original first %d bytes in order (got %d samples, first=%d, want first=%d)",
			windowBytes, len(got), firstOrZero(got), want[0])
	}
}

// firstOrZero returns the first sample of a window, or 0 when empty.
func firstOrZero(w []int16) int16 {
	if len(w) == 0 {
		return 0
	}
	return w[0]
}

// ---------------------------------------------------------------------------
// Per-device isolation
// ---------------------------------------------------------------------------

// TestPerDevice_Isolation pins that each device gets its own scorer instance
// and its own byte buffer: device b triggers on its audio while device a's
// silence never triggers, and neither device sees the other's bytes.
func TestPerDevice_Isolation(t *testing.T) {
	now := 1000.0
	fakeA := &fakeScorer{def: 0.0} // silence scores ~0
	fakeB := &fakeScorer{def: 0.9} // phrase audio scores high
	factory, builds := deviceFactory(map[string]deviceScorer{"cam_a": fakeA, "cam_b": fakeB})
	s, err := newScorer(testPhrase, 0.5, 2.0, fixedClock(&now), factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}

	// Positive audio for device b.
	posWindow := make([]byte, windowBytes)
	for i := range posWindow {
		posWindow[i] = 0x7F
	}
	rB, err := s.Process(posWindow, "cam_b")
	if err != nil {
		t.Fatalf("Process cam_b: %v", err)
	}
	if !rB.Triggered {
		t.Error("cam_b never triggered on high-score audio")
	}
	if rB.Score != 0.9 {
		t.Errorf("cam_b score = %v, want 0.9", rB.Score)
	}

	// Silence for device a across many windows: never triggers.
	for i := 0; i < 5; i++ {
		rA, err := s.Process(silenceWindow, "cam_a")
		if err != nil {
			t.Fatalf("Process cam_a: %v", err)
		}
		if rA.Triggered {
			t.Fatalf("cam_a triggered on silence at window %d", i)
		}
	}

	if *builds != 2 {
		t.Errorf("model constructed %d times for two devices, want 2 (per-device instances)", *builds)
	}
	if fakeA.callCount() != 5 || fakeB.callCount() != 1 {
		t.Errorf("window routing wrong: cam_a scored %d windows, cam_b %d (want 5 and 1)", fakeA.callCount(), fakeB.callCount())
	}
	if got := s.CurrentScore("cam_a"); got != 0.0 {
		t.Errorf("cam_a CurrentScore = %v, want 0.0", got)
	}
	if got := s.CurrentScore("cam_b"); got != 0.9 {
		t.Errorf("cam_b CurrentScore = %v, want 0.9", got)
	}
}

// TestLazyLoad_OncePerDeviceAndReused: the device scorer is constructed
// exactly once on the first scored chunk and reused for later windows.
func TestLazyLoad_OncePerDeviceAndReused(t *testing.T) {
	fake := &fakeScorer{def: 0.0}
	factory, builds := deviceFactory(map[string]deviceScorer{"dev": fake})
	s, err := newScorer(testPhrase, 0.5, 2.0, nil, factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}
	for i := 0; i < 4; i++ {
		if _, err := s.Process(silenceWindow, "dev"); err != nil {
			t.Fatalf("Process window %d: %v", i, err)
		}
	}
	if *builds != 1 {
		t.Errorf("model constructed %d times for 4 windows on one device, want 1", *builds)
	}
	if fake.callCount() != 4 {
		t.Errorf("scorer called %d times, want 4", fake.callCount())
	}
}

// ---------------------------------------------------------------------------
// Cooldown
// ---------------------------------------------------------------------------

// TestCooldown_SuppressedWithinCooldownEvenAfterReset mirrors
// test_second_trigger_suppressed_within_cooldown: a second trigger within the
// cooldown is suppressed even when reset() intervenes (reset clears buffers
// and scores, not the cooldown), and the trigger fires again once the
// cooldown has elapsed.
func TestCooldown_SuppressedWithinCooldownEvenAfterReset(t *testing.T) {
	now := 1000.0
	fake := &fakeScorer{def: 0.9}
	factory, _ := deviceFactory(map[string]deviceScorer{"dev": fake})
	s, err := newScorer(testPhrase, 0.5, 10.0, fixedClock(&now), factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}

	posWindow := bytesRepeat(0x7F, windowBytes)
	r, err := s.Process(posWindow, "dev")
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	if !r.Triggered {
		t.Fatal("positive clip must trigger")
	}

	// Re-feed within cooldown after a reset: suppressed.
	now += 5.0
	s.Reset("dev")
	if got := s.CurrentScore("dev"); got != 0.0 {
		t.Errorf("CurrentScore after Reset = %v, want 0.0 (scores cleared)", got)
	}
	r, err = s.Process(posWindow, "dev")
	if err != nil {
		t.Fatalf("Process after reset: %v", err)
	}
	if r.Triggered {
		t.Error("trigger fired 5 s after the previous one with a 10 s cooldown")
	}
	if r.Score != 0.9 {
		t.Errorf("score after reset+window = %v, want 0.9 (score still tracks the window)", r.Score)
	}
	if fake.resetCount() != 1 {
		t.Errorf("scorer prediction history reset %d times, want 1", fake.resetCount())
	}

	// After the cooldown elapses (15 s total >= 10 s) it triggers again.
	now += 10.0
	s.Reset("dev")
	r, err = s.Process(posWindow, "dev")
	if err != nil {
		t.Fatalf("Process after cooldown: %v", err)
	}
	if !r.Triggered {
		t.Error("trigger did not fire after the cooldown elapsed")
	}
}

// TestCooldown_PerDeviceIndependent mirrors
// test_per_device_cooldown_does_not_silence_other_devices: two devices fed
// the same positive audio each get their own trigger despite a long cooldown.
func TestCooldown_PerDeviceIndependent(t *testing.T) {
	now := 1000.0
	fakeA := &fakeScorer{def: 0.9}
	fakeB := &fakeScorer{def: 0.9}
	factory, _ := deviceFactory(map[string]deviceScorer{"cam_a": fakeA, "cam_b": fakeB})
	s, err := newScorer(testPhrase, 0.5, 60.0, fixedClock(&now), factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}
	posWindow := bytesRepeat(0x7F, windowBytes)

	rA, err := s.Process(posWindow, "cam_a")
	if err != nil {
		t.Fatalf("Process cam_a: %v", err)
	}
	if !rA.Triggered {
		t.Fatal("cam_a never triggered")
	}
	rB, err := s.Process(posWindow, "cam_b")
	if err != nil {
		t.Fatalf("Process cam_b: %v", err)
	}
	if !rB.Triggered {
		t.Error("cam_a's long cooldown must not suppress cam_b's trigger")
	}
}

// TestInterleavedDevices_DoNotShareAudio mirrors
// test_interleaved_devices_do_not_share_audio: frames from different devices
// must never land in one scoring window.
func TestInterleavedDevices_DoNotShareAudio(t *testing.T) {
	fakeA := &fakeScorer{def: 0.0}
	fakeB := &fakeScorer{def: 0.9}
	factory, _ := deviceFactory(map[string]deviceScorer{"cam_a": fakeA, "cam_b": fakeB})
	s, err := newScorer(testPhrase, 0.5, 0.0, nil, factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}
	posWindow := bytesRepeat(0x7F, windowBytes)
	triggeredA, triggeredB := false, false
	for i := 0; i < 4; i++ {
		ra, err := s.Process(silenceWindow, "cam_a")
		if err != nil {
			t.Fatalf("Process cam_a: %v", err)
		}
		rb, err := s.Process(posWindow, "cam_b")
		if err != nil {
			t.Fatalf("Process cam_b: %v", err)
		}
		triggeredA = triggeredA || ra.Triggered
		triggeredB = triggeredB || rb.Triggered
	}
	if !triggeredB {
		t.Error("cam_b windows must be built from cam_b audio only")
	}
	if triggeredA {
		t.Error("pure silence on cam_a must never trigger")
	}
	if len(fakeA.last) != windowSamples {
		t.Errorf("cam_a scored window holds %d samples, want %d", len(fakeA.last), windowSamples)
	}
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

// TestValidation_ThresholdAndCooldown pins the config validation: threshold
// must be in (0, 1] and cooldown must be >= 0.
func TestValidation_ThresholdAndCooldown(t *testing.T) {
	factory, _ := deviceFactory(nil)
	for _, tc := range []struct {
		name      string
		threshold float64
		cooldown  float64
		wantErr   bool
	}{
		{"valid default", 0.5, 2.0, false},
		{"threshold upper bound inclusive", 1.0, 2.0, false},
		{"cooldown zero allowed", 0.5, 0.0, false},
		{"threshold zero", 0.0, 2.0, true},
		{"threshold negative", -0.5, 2.0, true},
		{"threshold above one", 1.5, 2.0, true},
		{"cooldown negative", 0.5, -1.0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := newScorer(testPhrase, tc.threshold, tc.cooldown, nil, factory)
			if tc.wantErr && err == nil {
				t.Errorf("newScorer(threshold=%v, cooldown=%v): want error, got nil", tc.threshold, tc.cooldown)
			}
			if !tc.wantErr && err != nil {
				t.Errorf("newScorer(threshold=%v, cooldown=%v): unexpected error: %v", tc.threshold, tc.cooldown, err)
			}
		})
	}
}

// ---------------------------------------------------------------------------
// Real-model behaviour (skipped when the model is not staged)
// ---------------------------------------------------------------------------

// TestMissingModel_ProcessReturnsError: the model is NOT loaded by New (lazy
// per-device load); a missing model file surfaces as an error from Process
// naming the path, mirroring the oracle's FileNotFoundError from _ensure_model.
func TestMissingModel_ProcessReturnsError(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "does_not_exist", "hey_jarvis_v0.1.onnx")
	s, err := New(missing, testPhrase, 0.5, 2.0, nil)
	if err != nil {
		t.Fatalf("New(%s): want lazy construction without touching the model, got %v", missing, err)
	}
	_, err = s.Process(silenceWindow, "dev")
	if err == nil {
		t.Fatalf("Process with missing model %s: want error, got nil", missing)
	}
	if !strings.Contains(err.Error(), missing) {
		t.Errorf("error %q does not name the missing path %q", err.Error(), missing)
	}
}

// TestScoreRange_Silence runs the real model over silence and requires every
// score to be a valid probability in [0, 1] with no trigger at threshold 0.5.
func TestScoreRange_Silence(t *testing.T) {
	modelPath := requireWakewordModel(t)
	s, err := New(modelPath, testPhrase, 0.5, 2.0, nil)
	if err != nil {
		t.Fatalf("New(%s): %v", modelPath, err)
	}
	defer s.Close()

	for i := 0; i < 6; i++ {
		r, err := s.Process(silenceWindow, "dev")
		if err != nil {
			t.Fatalf("Process silence window %d: %v", i, err)
		}
		if math.IsNaN(r.Score) || r.Score < 0.0 || r.Score > 1.0 {
			t.Fatalf("silence window %d score %v outside [0,1]", i, r.Score)
		}
		if r.Triggered {
			t.Errorf("silence window %d triggered at threshold 0.5 (score %v)", i, r.Score)
		}
	}
}

// TestCurrentScore_UnknownDeviceIsZero pins the oracle's dict.get default.
func TestCurrentScore_UnknownDeviceIsZero(t *testing.T) {
	factory, _ := deviceFactory(map[string]deviceScorer{"dev": &fakeScorer{def: 0.3}})
	s, err := newScorer(testPhrase, 0.5, 2.0, nil, factory)
	if err != nil {
		t.Fatalf("newScorer: %v", err)
	}
	if got := s.CurrentScore("never_fed"); got != 0.0 {
		t.Errorf("CurrentScore(unknown) = %v, want 0.0", got)
	}
	r, err := s.Process(silenceWindow, "dev")
	if err != nil {
		t.Fatalf("Process: %v", err)
	}
	if got := s.CurrentScore("dev"); got != r.Score {
		t.Errorf("CurrentScore(dev) = %v, want latest result score %v", got, r.Score)
	}
	if got := s.CurrentScore("other"); got != 0.0 {
		t.Errorf("CurrentScore(other) = %v, want 0.0 (per-device scores)", got)
	}
}

// bytesRepeat returns n copies of b (test helper for PCM-shaped byte slices).
func bytesRepeat(b byte, n int) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = b
	}
	return out
}
