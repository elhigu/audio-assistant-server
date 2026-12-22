package endpoint

// Speculative-close tests: Config.SpeculativeCloseSeconds soft-closes the
// utterance EARLY (Outcome.Provisional) once the trailing silence run reaches
// the knob, WITHOUT resetting the silence run — the authoritative silence
// close (Outcome.Closed) still lands on the full SilenceThresholdSeconds
// timeline. A sustained speech resume (>= MinSpeechMS) after a provisional
// fires Outcome.Resumed; shorter blips only extend the capture (no Resumed).
// At most one Provisional per capture; Trigger/reset clear the state.

import "testing"

// specConfig is testConfig with the speculative knob on (1.0 s default).
func specConfig() Config {
	c := testConfig()
	c.SpeculativeCloseSeconds = 1.0
	return c
}

// countProvisional counts Provisional outcomes across one phase.
func countProvisional(outs []Outcome) int {
	n := 0
	for _, o := range outs {
		if o.Provisional {
			n++
		}
	}
	return n
}

// countResumed counts Resumed outcomes across one phase.
func countResumed(outs []Outcome) int {
	n := 0
	for _, o := range outs {
		if o.Resumed {
			n++
		}
	}
	return n
}

// Test 1: spec 1.0 s → Provisional exactly once, at silence chunk 32
// (32 × 32 ms = 1024 ms ≥ 1000 ms; chunk 31 is 992 ms — short). The
// authoritative close STILL lands at silence chunk 63 on the same, unreset
// silence run: the provisional must not restart the silence clock.
func TestMachine_SpeculativeProvisionalOncePerCapture(t *testing.T) {
	m := New(specConfig())
	tl := newTL(m)

	tl.feed("dev-a", 16, 0.0)
	tl.trig("dev-a", 0.75)
	tl.feed("dev-a", 32, 0.9) // ~1 s of speech latches speechStarted
	sil, outs := tl.feed("dev-a", 70, 0.0)
	_ = sil

	expectQuiet(t, outs[:32], "pre-provisional silence")
	if !outs[32].Provisional {
		t.Fatalf("expected Provisional at silence chunk 32 (run 1024 ms), got %+v", outs[32])
	}
	if outs[32].Closed != nil || outs[32].Cancelled {
		t.Fatalf("Provisional must not close or cancel: %+v", outs[32])
	}
	expectQuiet(t, outs[33:63], "post-provisional pre-close")
	if countProvisional(outs) != 1 {
		t.Errorf("Provisional fired %d times, want exactly 1 per capture", countProvisional(outs))
	}
	if outs[testSilenceChunk].Closed == nil {
		t.Fatalf("expected authoritative Close at silence chunk %d (unreset run), got no outcome", testSilenceChunk)
	}
	if outs[testSilenceChunk].Closed.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q", outs[testSilenceChunk].Closed.FinalizedBy, FinalizedBySilence)
	}
}

// Test 2: knob 0 (off) → no Provisional, no Resumed; behaviour identical to
// the pre-knob machine (close at chunk 63).
func TestMachine_SpeculativeDisabled_NoOutcomes(t *testing.T) {
	c := testConfig() // SpeculativeCloseSeconds zero value = off
	c.SpeculativeCloseSeconds = 0
	m := New(c)
	tl := newTL(m)

	tl.feed("dev-a", 16, 0.0)
	tl.trig("dev-a", 0.75)
	tl.feed("dev-a", 32, 0.9)
	tl.feed("dev-a", 40, 0.9) // extended speech: nothing may fire with the knob off
	_, outs := tl.feed("dev-a", 70, 0.0)

	if countProvisional(outs) != 0 {
		t.Errorf("Provisional fired with knob off")
	}
	if countResumed(outs) != 0 {
		t.Errorf("Resumed fired with knob off")
	}
	if outs[testSilenceChunk].Closed == nil {
		t.Fatal("expected Close at silence chunk 63 with knob off")
	}
}

// Test 3: sub-MinSpeechMS blip after a provisional extends the capture
// WITHOUT firing Resumed and WITHOUT cancelling the speculative state: no
// second Provisional, and the close lands 63 silence chunks after the blip
// ends (the silence run restarts after the blip, as always).
func TestMachine_SpeculativeResumeBlip_NoResumed(t *testing.T) {
	m := New(specConfig())
	tl := newTL(m)

	tl.feed("dev-a", 16, 0.0)
	tl.trig("dev-a", 0.75)
	tl.feed("dev-a", 32, 0.9)
	_, outs1 := tl.feed("dev-a", 40, 0.0) // provisional at index 32

	if !outs1[32].Provisional {
		t.Fatalf("expected Provisional at silence chunk 32, got %+v", outs1[32])
	}

	// 5-chunk speech blip (160 ms < 250 ms): capture extends, no Resumed.
	blip, outs2 := tl.feed("dev-a", 5, 0.9)
	_ = blip
	expectQuiet(t, outs2, "blip phase")
	if countResumed(outs2) != 0 {
		t.Errorf("Resumed fired for a 160 ms blip (< MinSpeechMS), want none")
	}

	// Silence resumes; close lands 63 chunks into the RESTARTED silence run,
	// and no second Provisional fires (speculativeDone already spent).
	_, outs3 := tl.feed("dev-a", 70, 0.0)
	expectQuiet(t, outs3[:testSilenceChunk], "post-blip silence")
	if countProvisional(outs3) != 0 {
		t.Errorf("second Provisional fired within one capture")
	}
	if outs3[testSilenceChunk].Closed == nil {
		t.Fatalf("expected Close at post-blip silence chunk %d, got no outcome", testSilenceChunk)
	}
	if outs3[testSilenceChunk].Closed.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q", outs3[testSilenceChunk].Closed.FinalizedBy, FinalizedBySilence)
	}
}

// Test 4: sustained resume (>= MinSpeechMS) after a provisional fires
// Resumed exactly once — at candidate chunk 8 (8 × 32 ms = 256 ms ≥ 250 ms;
// chunk 7 is 224 ms — short) — then the capture continues and the
// authoritative close still lands on the following silence timeline.
func TestMachine_SpeculativeResumedAfterSustainedSpeech(t *testing.T) {
	m := New(specConfig())
	tl := newTL(m)

	tl.feed("dev-a", 16, 0.0)
	tl.trig("dev-a", 0.75)
	tl.feed("dev-a", 32, 0.9)
	_, outs1 := tl.feed("dev-a", 40, 0.0)
	if !outs1[32].Provisional {
		t.Fatalf("expected Provisional at silence chunk 32, got %+v", outs1[32])
	}

	res, outs2 := tl.feed("dev-a", 20, 0.9) // resumed speech
	_ = res
	expectQuiet(t, outs2[:8], "pre-resume speech")
	if !outs2[8].Resumed {
		t.Fatalf("expected Resumed at speech chunk 8 (run 256 ms), got %+v", outs2[8])
	}
	if outs2[8].Closed != nil || outs2[8].Cancelled {
		t.Fatalf("Resumed must not close or cancel: %+v", outs2[8])
	}
	expectQuiet(t, outs2[9:], "post-resume speech")
	if countProvisional(outs2) != 0 {
		t.Errorf("Provisional fired again after the first one")
	}

	// The exchange stays open: silence after the resume still closes at 63.
	_, outs3 := tl.feed("dev-a", 70, 0.0)
	expectQuiet(t, outs3[:testSilenceChunk], "final silence")
	if outs3[testSilenceChunk].Closed == nil {
		t.Fatalf("expected Close at silence chunk %d after resume, got no outcome", testSilenceChunk)
	}
}

// Test 5: a new Trigger restarts capture and clears the speculative state:
// the fresh capture can go Provisional again (one per capture, per chain).
func TestMachine_SpeculativeStateResetsOnTrigger(t *testing.T) {
	m := New(specConfig())
	tl := newTL(m)

	tl.feed("dev-a", 16, 0.0)
	tl.trig("dev-a", 0.75)
	tl.feed("dev-a", 32, 0.9)
	_, outs1 := tl.feed("dev-a", 40, 0.0)
	if !outs1[32].Provisional {
		t.Fatalf("expected Provisional at silence chunk 32, got %+v", outs1[32])
	}

	// Second Trigger mid-silence: restarts capture; state cleared.
	tl.trig("dev-a", 0.8)
	tl.feed("dev-a", 32, 0.9)
	_, outs2 := tl.feed("dev-a", 70, 0.0)
	if countProvisional(outs2) != 1 || !outs2[32].Provisional {
		t.Errorf("fresh capture after Trigger: Provisional count = %d, want 1 at chunk 32 (%+v)", countProvisional(outs2), outs2[32])
	}
	if outs2[testSilenceChunk].Closed == nil {
		t.Fatal("expected Close at silence chunk 63 of the restarted capture")
	}
}
