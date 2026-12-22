package endpoint

// Synthetic-timeline tests for the VAD-gated endpointing state machine.
//
// Every test drives a Machine through an explicit chunk timeline: each
// Add() call carries one deterministic 1024-byte chunk (512 samples @
// 16 kHz PCM16LE) with an explicit time.Time and VAD probability. The
// timeline helper `tl` keeps a global chunk counter (so every chunk's bytes
// are unique and byte comparisons catch any reordering), a monotonic ts
// (32 ms per chunk), and the full stream of bytes fed so far, so expected
// PreAudio/PostAudio streams can be asserted byte-for-byte.
//
// Default config under test (global-constraints endpointing defaults):
// pre-roll 1.0 s (32000 B), min speech 250 ms, silence threshold 2.0 s,
// max utterance 30 s (960000 B), max wait for speech 10 s, vad threshold 0.5.

import (
	"bytes"
	"math"
	"testing"
	"time"
)

const (
	testChunkSize = 1024 // 512 samples × 2 bytes, PCM16LE @ 16 kHz
	testStep      = 32 * time.Millisecond

	// Derived from testConfig() below.
	testRingBytes    = 32000 // PreRollSeconds 1.0 × 16000 × 2
	testCapBytes     = 960000
	testCancelChunk  = 313 // first chunk with capture age >= 10 s (313 × 32 ms = 10016 ms)
	testSilenceChunk = 63  // first silence chunk with run >= 2.0 s (63 × 32 ms = 2016 ms)
)

var testBaseTime = time.Date(2026, 12, 11, 12, 0, 0, 0, time.UTC)

func testConfig() Config {
	return Config{
		PreRollSeconds:          1.0,
		MinSpeechMS:             250,
		SilenceThresholdSeconds: 2.0,
		MaxUtteranceSeconds:     30.0,
		MaxWaitForSpeechSeconds: 10.0,
		VadThreshold:            0.5,
		SampleRate:              16000,
	}
}

// chunkBytes builds a deterministic 1024-byte chunk. The first two bytes
// encode the global chunk index (uint16 LE) so that any scrambling of byte
// order inside the pre-roll ring or utterance buffers is caught by the
// byte-equality assertions.
func chunkBytes(i int) []byte {
	b := make([]byte, testChunkSize)
	b[0] = byte(i)
	b[1] = byte(i >> 8)
	for j := 2; j < len(b); j++ {
		b[j] = byte(i*131 + j*7)
	}
	return b
}

// tl drives a Machine along a synthetic chunk timeline.
type tl struct {
	m   *Machine
	ctr int       // global chunk counter → unique deterministic payloads
	ts  time.Time // ts of the next chunk to feed
	all []byte    // every byte fed so far, in order
}

func newTL(m *Machine) *tl {
	return &tl{m: m, ts: testBaseTime}
}

// feed feeds n chunks of the given VAD probability for deviceID, advancing
// ts by testStep per chunk. It returns the phase's bytes and the per-chunk
// outcomes. The first post-trigger chunk therefore carries the trigger's ts
// (capture age 0).
func (t *tl) feed(deviceID string, n int, prob float32) (fed []byte, outs []Outcome) {
	fed = make([]byte, 0, n*testChunkSize)
	outs = make([]Outcome, 0, n)
	for i := 0; i < n; i++ {
		b := chunkBytes(t.ctr)
		t.ctr++
		fed = append(fed, b...)
		t.all = append(t.all, b...)
		outs = append(outs, t.m.Add(deviceID, b, t.ts, prob))
		t.ts = t.ts.Add(testStep)
	}
	return fed, outs
}

// trig triggers the wakeword for deviceID at the timeline's current ts.
func (t *tl) trig(deviceID string, score float64) time.Time {
	t.m.Trigger(deviceID, score, t.ts)
	return t.ts
}

// since returns all bytes fed after the given mark (len(t.all) at mark time).
func (t *tl) since(mark int) []byte { return t.all[mark:] }

func countClosed(outs ...[]Outcome) int {
	n := 0
	for _, phase := range outs {
		for _, o := range phase {
			if o.Closed != nil {
				n++
			}
		}
	}
	return n
}

// expectQuiet asserts every outcome in the phase is the zero Outcome.
func expectQuiet(t *testing.T, phase []Outcome, label string) {
	t.Helper()
	for i, o := range phase {
		if o.Closed != nil || o.Cancelled {
			t.Fatalf("%s: unexpected outcome at chunk %d (Closed=%v Cancelled=%v)", label, i, o.Closed, o.Cancelled)
		}
	}
}

// Test 1: speech 1s + silence 2.0s → Close on the chunk where the silence
// run exceeds 2.0s; PreAudio is exactly the frozen 1.0s pre-roll ring.
func TestMachine_CloseAfterTrailingSilence(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	// ~1.5 s of idle audio: the ring (32000 B) wraps and keeps the newest
	// 32000 bytes of the idle stream.
	idle, _ := tl.feed("dev-a", 48, 0.0)
	trigAt := tl.trig("dev-a", 0.75)
	postMark := len(tl.all)

	speech, _ := tl.feed("dev-a", 32, 0.9) // ~1 s of speech
	_, outs := tl.feed("dev-a", 70, 0.0)

	// Close must land exactly on silence chunk 63 (run 2016 ms >= 2000 ms);
	// chunk 62 is 1984 ms — still short.
	expectQuiet(t, outs[:testSilenceChunk], "pre-close silence")
	if outs[testSilenceChunk].Closed == nil {
		t.Fatalf("expected Close at silence chunk %d, got no outcome", testSilenceChunk)
	}
	u := outs[testSilenceChunk].Closed

	if u.FinalizedBy != "silence" {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, "silence")
	}
	if u.DeviceID != "dev-a" {
		t.Errorf("DeviceID = %q, want %q", u.DeviceID, "dev-a")
	}
	if !u.TriggeredAt.Equal(trigAt) {
		t.Errorf("TriggeredAt = %v, want %v", u.TriggeredAt, trigAt)
	}
	if u.WakewordScore != 0.75 {
		t.Errorf("WakewordScore = %v, want 0.75", u.WakewordScore)
	}

	// PreAudio == exactly the frozen ring: the last 1.0 s (32000 B) of the
	// idle stream fed before the trigger.
	if len(u.PreAudio) != testRingBytes {
		t.Errorf("len(PreAudio) = %d, want %d", len(u.PreAudio), testRingBytes)
	}
	wantPre := idle[len(idle)-testRingBytes:]
	if !bytes.Equal(u.PreAudio, wantPre) {
		t.Error("PreAudio != frozen last-1.0s pre-roll ring (byte mismatch)")
	}

	// PostAudio == all post-trigger bytes, including the closing chunk.
	wantPost := tl.since(postMark)
	wantPost = wantPost[:len(speech)+(testSilenceChunk+1)*testChunkSize]
	if !bytes.Equal(u.PostAudio, wantPost) {
		t.Errorf("PostAudio (%d B) != all post-trigger bytes (%d B)", len(u.PostAudio), len(wantPost))
	}
	if len(u.PostAudio) != (32+testSilenceChunk+1)*testChunkSize {
		t.Errorf("len(PostAudio) = %d, want %d", len(u.PostAudio), (32+testSilenceChunk+1)*testChunkSize)
	}

	// After close, frames flow back to pre-roll rotation: a second trigger
	// freezes a ring whose newest bytes are the post-close idle chunks.
	idle2, _ := tl.feed("dev-a", 16, 0.0)
	trig2 := tl.trig("dev-a", 0.9)
	tl.feed("dev-a", 32, 0.9)
	_, outs2 := tl.feed("dev-a", 70, 0.0)
	expectQuiet(t, outs2[:testSilenceChunk], "second-utterance pre-close")
	if outs2[testSilenceChunk].Closed == nil {
		t.Fatal("expected Close for the second utterance")
	}
	u2 := outs2[testSilenceChunk].Closed
	if !u2.TriggeredAt.Equal(trig2) {
		t.Errorf("second TriggeredAt = %v, want %v", u2.TriggeredAt, trig2)
	}
	if len(u2.PreAudio) != testRingBytes {
		t.Errorf("second len(PreAudio) = %d, want %d", len(u2.PreAudio), testRingBytes)
	}
	if !bytes.HasSuffix(u2.PreAudio, idle2) {
		t.Error("second PreAudio does not end with post-close idle chunks — pre-roll rotation did not resume after Close")
	}
}

// Test 2: a 200 ms speech blip (< 250 ms min speech) never latches
// speechStarted, so the silence threshold can never Close; the capture
// instead cancels once its age reaches MaxWaitForSpeechSeconds.
func TestMachine_ShortBlipDoesNotStartTimer(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 48, 0.0)
	tl.trig("dev-a", 0.6)

	// 7 × 32 ms = 192 ms of speech — below the 250 ms minimum run.
	_, blipOuts := tl.feed("dev-a", 7, 0.9)
	expectQuiet(t, blipOuts, "speech blip")

	// Long silence: no Close may ever happen (speechStarted never true);
	// the only outcome is the Cancel at capture age >= 10 s. The first
	// silence chunk sits at trigger ts + 7*32 ms, so its age is
	// 224 ms + i*32 ms → age >= 10000 ms first at i = 306 (10016 ms).
	const firstCancel = 306
	_, outs := tl.feed("dev-a", 320, 0.0)
	for i, o := range outs {
		if o.Closed != nil {
			t.Fatalf("unexpected Close at silence chunk %d — short blip must not start the silence timer", i)
		}
		if i < firstCancel && o.Cancelled {
			t.Fatalf("early Cancel at silence chunk %d", i)
		}
	}
	if !outs[firstCancel].Cancelled {
		t.Fatalf("expected Cancel at silence chunk %d (age >= 10 s)", firstCancel)
	}
	expectQuiet(t, outs[firstCancel+1:], "post-cancel silence")
}

// Test 3 (Review Focus #4): wakeword false positive with no speech
// following → the capture cancels at MaxWaitForSpeechSeconds and ZERO bytes
// are ever emitted to STT (Closed == nil on every outcome).
func TestMachine_NoSpeech_CancelsWithoutDecode(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 10, 0.0)
	tl.trig("dev-a", 0.95) // high-confidence false positive

	// 10.24 s of pure silence. Capture age = i*32 ms → first Cancel at
	// chunk 313 (10016 ms >= 10000 ms).
	_, outs := tl.feed("dev-a", 320, 0.0)
	for i, o := range outs {
		if i < testCancelChunk && (o.Closed != nil || o.Cancelled) {
			t.Fatalf("unexpected outcome at silence chunk %d", i)
		}
		if o.Closed != nil {
			t.Fatalf("chunk %d: Close emitted to STT during no-speech capture", i)
		}
	}
	o := outs[testCancelChunk]
	if !o.Cancelled || o.Closed != nil {
		t.Fatalf("chunk %d: Cancelled=%v Closed=%v, want Cancelled=true Closed=nil", testCancelChunk, o.Cancelled, o.Closed)
	}
	expectQuiet(t, outs[testCancelChunk+1:], "post-cancel")

	// The cancel is terminal: no Utterance was ever produced for this device.
	if countClosed(outs) != 0 {
		t.Fatal("a Utterance escaped the no-speech capture")
	}
}

// Test 4: 30 s of continuous speech → force-close at MaxUtteranceSeconds
// with FinalizedBy "cap".
func TestMachine_MaxUtteranceForceClose(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 5, 0.0)
	trigAt := tl.trig("dev-a", 0.7)

	// Continuous speech, 940 chunks ≈ 30.08 s. Cap = 960000 B → the close
	// lands on chunk 937 (938 × 1024 = 960512 B >= 960000 B).
	const capChunk = 937
	_, outs := tl.feed("dev-a", 940, 0.9)
	expectQuiet(t, outs[:capChunk], "pre-cap speech")
	if outs[capChunk].Closed == nil {
		t.Fatalf("expected cap Close at chunk %d", capChunk)
	}
	u := outs[capChunk].Closed
	if u.FinalizedBy != "cap" {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, "cap")
	}
	if len(u.PostAudio) != (capChunk+1)*testChunkSize {
		t.Errorf("len(PostAudio) = %d, want %d", len(u.PostAudio), (capChunk+1)*testChunkSize)
	}
	if len(u.PostAudio) < testCapBytes {
		t.Errorf("len(PostAudio) = %d < cap %d", len(u.PostAudio), testCapBytes)
	}
	if !u.TriggeredAt.Equal(trigAt) {
		t.Errorf("TriggeredAt = %v, want %v", u.TriggeredAt, trigAt)
	}
	if u.WakewordScore != 0.7 {
		t.Errorf("WakewordScore = %v, want 0.7", u.WakewordScore)
	}
}

// Test 5: a second Trigger during capture restarts accumulation: single
// Close, TriggeredAt/Score from the second trigger, PostAudio from the
// second trigger only, PreAudio still the ORIGINAL frozen ring.
func TestMachine_RetriggerRestarts(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	idle, _ := tl.feed("dev-a", 48, 0.0)
	tl.trig("dev-a", 0.6)
	_, speech1Outs := tl.feed("dev-a", 32, 0.9) // 1 s speech under trigger 1
	expectQuiet(t, speech1Outs, "first capture")

	t2 := tl.trig("dev-a", 0.8) // re-trigger mid-capture
	postMark := len(tl.all)

	_, speech2Outs := tl.feed("dev-a", 32, 0.9) // 1 s speech
	_, silOuts := tl.feed("dev-a", 70, 0.0)     // trailing silence → close at chunk 63
	expectQuiet(t, speech2Outs, "post-retrigger speech")
	expectQuiet(t, silOuts[:testSilenceChunk], "post-retrigger pre-close silence")

	// Exactly ONE Close across the whole timeline.
	if n := countClosed(speech1Outs, speech2Outs, silOuts); n != 1 {
		t.Fatalf("Close count = %d, want 1", n)
	}
	if silOuts[testSilenceChunk].Closed == nil {
		t.Fatal("expected silence Close after re-trigger")
	}
	u := silOuts[testSilenceChunk].Closed

	if !u.TriggeredAt.Equal(t2) {
		t.Errorf("TriggeredAt = %v, want second trigger %v", u.TriggeredAt, t2)
	}
	if u.WakewordScore != 0.8 {
		t.Errorf("WakewordScore = %v, want 0.8 (second trigger's score)", u.WakewordScore)
	}
	if u.FinalizedBy != "silence" {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, "silence")
	}

	// PostAudio == post-second-trigger bytes only (first trigger's speech is
	// discarded, not appended).
	wantPost := tl.since(postMark)[:(32+testSilenceChunk+1)*testChunkSize]
	if !bytes.Equal(u.PostAudio, wantPost) {
		t.Errorf("PostAudio (%d B) != post-second-trigger bytes (%d B)", len(u.PostAudio), len(wantPost))
	}

	// PreAudio == the ORIGINAL frozen ring (kept across the re-trigger).
	wantPre := idle[len(idle)-testRingBytes:]
	if !bytes.Equal(u.PreAudio, wantPre) {
		t.Error("PreAudio != original frozen pre-roll ring — re-trigger must keep it")
	}
}

// Test 6: devices are fully isolated — dev-b's speech activity interleaved
// with dev-a's silence never closes or cancels dev-a, and an untriggered
// device never produces outcomes at all.
func TestMachine_DeviceIsolation(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 20, 0.0)
	tl.feed("dev-b", 20, 0.0)
	tl.feed("dev-c", 20, 0.0) // dev-c is never triggered

	tl.trig("dev-a", 0.6)
	tl.trig("dev-b", 0.9)

	// Interleave: dev-a silence (2 chunks/round), dev-b speech (2 chunks/round).
	// Each round advances ts by 4 × 32 ms, so dev-a's chunk at round r slot s
	// has capture age (4r+s) × 32 ms → age >= 10000 ms first at r=78, s=1.
	const (
		rounds      = 160
		cancelRound = 78
	)
	for r := 0; r < rounds; r++ {
		_, aOuts := tl.feed("dev-a", 2, 0.0)
		for s, o := range aOuts {
			switch {
			case r < cancelRound || (r == cancelRound && s == 0):
				if o.Closed != nil || o.Cancelled {
					t.Fatalf("dev-a outcome at round %d slot %d (b's activity leaked into a)", r, s)
				}
			case r == cancelRound && s == 1:
				if !o.Cancelled || o.Closed != nil {
					t.Fatalf("dev-a: want Cancel at round %d slot %d, got Closed=%v Cancelled=%v", r, s, o.Closed, o.Cancelled)
				}
			default: // r > cancelRound: device idle again → zero outcomes
				if o.Closed != nil || o.Cancelled {
					t.Fatalf("dev-a outcome at round %d slot %d after cancel", r, s)
				}
			}
		}
		_, bOuts := tl.feed("dev-b", 2, 0.9)
		expectQuiet(t, bOuts, "dev-b speech")
	}

	// dev-b, triggered and continuously talking, must never close or cancel
	// across the whole run (320 chunks < cap, speechStarted latched, no silence).
	// (Checked per-round above.) An untriggered device must stay silent too.
	_, cOuts := tl.feed("dev-c", 8, 0.9)
	expectQuiet(t, cOuts, "dev-c untriggered")
}

// Test 7: NaN probabilities (VAD errors) buffer the audio but skip timing:
// the silence run is neither advanced nor reset by them, the Close still
// happens on the real silence run, and the cap still bounds a capture in
// which VAD never recovers.
func TestMachine_NaNProbSkipsTiming(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)
	nan := float32(math.NaN())

	tl.feed("dev-a", 48, 0.0)
	tl.trig("dev-a", 0.7)
	postMark := len(tl.all)   // PostAudio spans ALL post-trigger bytes, speech included
	tl.feed("dev-a", 32, 0.9) // real speech → speechStarted latched

	// 30 real silence chunks, then 20 NaN chunks wedged INTO the silence
	// run, then 34 more real silence. If NaN skipped-timing-as-reset (or
	// advanced the timer), the Close would land later than chunk 13 of the
	// final phase; if NaN closed/cancelled anything, the quiet asserts catch
	// it. The Close must land exactly where the REAL silence run crosses
	// 2.0 s: silence chunk 63 overall = final-phase index 13 (50+13 = 63).
	_, o1 := tl.feed("dev-a", 30, 0.0)
	_, o2 := tl.feed("dev-a", 20, nan)
	_, o3 := tl.feed("dev-a", 34, 0.0)
	expectQuiet(t, o1, "initial silence")
	expectQuiet(t, o2, "NaN chunks")
	expectQuiet(t, o3[:13], "post-NaN silence before close")
	if o3[13].Closed == nil {
		t.Fatal("expected Close at post-NaN silence chunk 13 — NaN must not shift the real silence run")
	}
	u := o3[13].Closed
	if u.FinalizedBy != "silence" {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, "silence")
	}

	// NaN chunks are BUFFERED: PostAudio spans speech(32) + silence(30) +
	// NaN(20) + closing silence(14) = 96 chunks and contains the NaN
	// phase's bytes verbatim.
	wantPost := tl.since(postMark)[:96*testChunkSize]
	if !bytes.Equal(u.PostAudio, wantPost) {
		t.Errorf("PostAudio (%d B) != all post-trigger bytes incl. NaN phase (%d B)", len(u.PostAudio), len(wantPost))
	}

	// "cap still bounds": a fresh capture whose VAD never produces a valid
	// probability after speech started can never Close on timing and never
	// Cancels (speechStarted is latched) — the cap force-closes it.
	tl.trig("dev-a", 0.5)
	mark2 := len(tl.all)
	_, sp := tl.feed("dev-a", 32, 0.9) // latch speechStarted
	expectQuiet(t, sp, "latch speech")
	// Cap 960000 B = 937.5 chunks → close at total chunk 938 = NaN index
	// 905 (32 speech + 906 NaN).
	const nanCapIndex = 905
	_, nOuts := tl.feed("dev-a", 940, nan)
	expectQuiet(t, nOuts[:nanCapIndex], "NaN pre-cap")
	if nOuts[nanCapIndex].Closed == nil {
		t.Fatalf("expected cap Close at NaN chunk %d", nanCapIndex)
	}
	u2 := nOuts[nanCapIndex].Closed
	if u2.FinalizedBy != "cap" {
		t.Errorf("FinalizedBy = %q, want %q", u2.FinalizedBy, "cap")
	}
	if !bytes.Equal(u2.PostAudio, tl.since(mark2)[:938*testChunkSize]) {
		t.Errorf("capped PostAudio (%d B) != all buffered bytes (%d B)", len(u2.PostAudio), 938*testChunkSize)
	}
}

// Test 8 (THE BUG FIX): speech chunks spanning 8 s + 2.1 s of trailing
// silence must Close with the FULL post-trigger audio (~10.1 s ≈ 323200 B),
// not the Python oracle's 96000 B (~3 s) post-window truncation.
func TestMachine_LongUtteranceNotTruncated(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 40, 0.0)
	tl.trig("dev-a", 0.85)
	postMark := len(tl.all)

	// 8 s of continuous speech: 250 chunks × 32 ms.
	_, speechOuts := tl.feed("dev-a", 250, 0.9)
	expectQuiet(t, speechOuts, "long speech")

	// 2.1 s of silence: Close when the run crosses 2.0 s → silence chunk 63
	// (64 chunks fed to the Close).
	const silenceFed = 66 // 2112 ms — more than enough to cross 2.0 s
	_, silOuts := tl.feed("dev-a", silenceFed, 0.0)
	expectQuiet(t, silOuts[:testSilenceChunk], "pre-close silence")
	if silOuts[testSilenceChunk].Closed == nil {
		t.Fatal("expected silence Close")
	}
	u := silOuts[testSilenceChunk].Closed
	if u.FinalizedBy != "silence" {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, "silence")
	}

	// 250 speech + 64 silence = 314 chunks = 321536 B ≈ 10.05 s of audio.
	const wantLen = (250 + testSilenceChunk + 1) * testChunkSize // 321536
	if len(u.PostAudio) != wantLen {
		t.Errorf("len(PostAudio) = %d, want %d", len(u.PostAudio), wantLen)
	}
	if len(u.PostAudio) < 320000 {
		t.Errorf("len(PostAudio) = %d B < 320000 B (~10.1 s) — utterance truncated", len(u.PostAudio))
	}
	if len(u.PostAudio) == 96000 {
		t.Fatal("PostAudio truncated to the oracle's defective 96000 B post-window")
	}
	if !bytes.Equal(u.PostAudio, tl.since(postMark)[:wantLen]) {
		t.Error("PostAudio != every post-trigger byte, in order")
	}
}
