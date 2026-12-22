package orchestrator

// Lost-VAD regression tests (review finding 7): one VAD Process error used
// to disable endpointing for the rest of the capture. dropVAD unlinked the
// session and ensureVAD only ran at the NEXT Trigger, so every later chunk
// rode the NaN sentinel — the machine skipped the silence timing and the
// cap-close auto-continued on the speech run latched BEFORE the loss. A
// sender that went quiet after the error therefore ran the capture to the
// utterance cap and kept continuing (unbounded with MaxAutoContinuations 0),
// streaming full-cap room audio to STT and the LLM forever. The fix treats a
// lost VAD as END OF SPEECH: the in-flight capture closes at the loss with
// the audio buffered so far, the broken VAD is dropped, and the next Trigger
// re-creates a session.

import (
	"errors"
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/vad"
	"audioserver/internal/wakeword"
)

// flakyVAD replays `probs` (one per Process call, last reused past the end)
// for its first `failAfter` calls, then returns (0, err) forever — the lost
// VAD. It records Close (the dropVAD path) for the teardown assertion.
type flakyVAD struct {
	mu         sync.Mutex
	probs      []float32
	failAfter  int
	calls      int
	closedFlag bool
}

func (v *flakyVAD) Reset() {}

func (v *flakyVAD) Process(chunk []int16) (float32, error) {
	if len(chunk) != 512 {
		return 0, errors.New("vad: chunk must be exactly 512 samples")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.calls++
	if v.calls > v.failAfter {
		return 0, errTest
	}
	if len(v.probs) == 0 {
		return 0, nil
	}
	if v.calls > len(v.probs) {
		return v.probs[len(v.probs)-1], nil
	}
	return v.probs[v.calls-1], nil
}

func (v *flakyVAD) Close() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.closedFlag = true
	return nil
}

func (v *flakyVAD) isClosed() bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.closedFlag
}

func allSpeech(n int) []float32 {
	probs := make([]float32, n)
	for i := range probs {
		probs[i] = 0.9
	}
	return probs
}

// TestOrchestrator_VADLostMidCapture_ClosesAsEndOfSpeechNotRunaway drives
// the orchestrator frame path (the reviewer reproduced at the endpoint layer
// only): the VAD fails its first Process call AFTER 12 speech chunks (~0.56 s
// into the utterance — the review's "0.6 s into speech"), and the user goes
// quiet. The capture must CLOSE at the loss (one small end-of-speech
// utterance), not run to the 5 s cap and auto-continue every cap close on
// the pre-loss run. 200 frames are fed — well past the ~79 frames per cap
// cycle the buggy path needs to close twice.
func TestOrchestrator_VADLostMidCapture_ClosesAsEndOfSpeechNotRunaway(t *testing.T) {
	sink := &captureSink{}
	cfg := testConfig() // cap 5 s = 160000 B; MaxAutoContinuations 0 = unlimited
	cfg.Capture = sink.add
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	flaky := &flakyVAD{probs: allSpeech(16), failAfter: 12}
	factory := func() (vad.VAD, error) { return flaky, nil }
	o := New(cfg, store, bus, triggerFirstWW(), factory,
		&fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	const frames = 200
	feed(o, "cam_vad", frames, 0x01, t0)
	// LastSeen is written in step 1 of every frame's processFrame, so once
	// it equals the LAST frame's ts every frame has been processed and the
	// (synchronous, pipeline-goroutine) capture sink is fully populated.
	waitDeviceLastSeen(t, store, "cam_vad", t0.Add(time.Duration(frames-1)*testStep))

	got := sink.snapshot()
	if len(got) != 1 {
		t.Fatalf("captured %d utterances, want exactly 1: the lost VAD must END "+
			"the capture, not ride the NaN sentinel to the cap and auto-continue", len(got))
	}
	u := got[0]
	if u.FinalizedBy != "silence" {
		t.Errorf("FinalizedBy = %q, want silence (end-of-speech close)", u.FinalizedBy)
	}
	// Frames 1-6 = 12 speech chunks + the error chunk = 13 × 1024 B: every
	// byte buffered up to the loss, nothing past it.
	if len(u.PostAudio) != 13*1024 {
		t.Errorf("PostAudio = %d B, want %d (audio up to and including the error chunk)",
			len(u.PostAudio), 13*1024)
	}
	if !flaky.isClosed() {
		t.Error("the broken VAD was not closed (dropVAD)")
	}
	waitForComponentStatus(t, store, "vad", "error")

	// No runaway: the detection worker must not publish a second
	// speech_detected within the settle window (the buggy path published
	// one per cap cycle, forever).
	rec.waitFor(t, "speech_detected")
	deadline := time.Now().Add(500 * time.Millisecond)
	for {
		if n := len(rec.ofType("speech_detected")); n != 1 {
			t.Fatalf("runaway continuations: %d speech_detected events, want 1", n)
		}
		if time.Now().After(deadline) {
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// TestOrchestrator_VADLost_RecreatesAtNextTrigger pins the recovery half of
// the fix: the loss close must not cost the device endpointing for good —
// the broken VAD is dropped, and the NEXT Trigger re-creates a session
// (ensureVAD) whose capture closes normally on silence.
func TestOrchestrator_VADLost_RecreatesAtNextTrigger(t *testing.T) {
	sink := &captureSink{}
	cfg := testConfig()
	cfg.Capture = sink.add
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)

	flaky := &flakyVAD{probs: allSpeech(16), failAfter: 12}
	healthy := &fakeVAD{probs: detectionProbs()}
	created := 0
	factory := func() (vad.VAD, error) {
		created++
		if created == 1 {
			return flaky, nil
		}
		return healthy, nil
	}
	// Trigger on calls 1 and 20: capture 2 starts after the loss close
	// (frame 7), on the re-created healthy VAD.
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 || call == 20 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	o := New(cfg, store, bus, ww, factory, &fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	const frames = 30
	feed(o, "cam_vad", frames, 0x01, t0)
	waitDeviceLastSeen(t, store, "cam_vad", t0.Add(time.Duration(frames-1)*testStep))

	if created != 2 {
		t.Errorf("factory calls = %d, want 2 (broken VAD dropped, re-created at the next Trigger)", created)
	}
	waitForComponentStatus(t, store, "vad", "ok")

	// Both captures close: the loss close and capture 2's silence close.
	deadline := time.Now().Add(5 * time.Second)
	for len(rec.ofType("speech_detected")) < 2 {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for the second speech_detected (have %d events)", len(rec.all()))
		}
		time.Sleep(2 * time.Millisecond)
	}
	got := sink.snapshot()
	if len(got) != 2 {
		t.Fatalf("captured %d utterances, want 2", len(got))
	}
	if got[0].FinalizedBy != "silence" || len(got[0].PostAudio) != 13*1024 {
		t.Errorf("capture 1 = finalized_by %q, post %d B; want silence, %d",
			got[0].FinalizedBy, len(got[0].PostAudio), 13*1024)
	}
	if got[1].FinalizedBy != "silence" {
		t.Errorf("capture 2 FinalizedBy = %q, want silence (closed on trailing silence)", got[1].FinalizedBy)
	}
}
