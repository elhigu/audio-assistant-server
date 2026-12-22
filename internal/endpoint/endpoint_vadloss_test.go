package endpoint

// Lost-VAD tests for the endpoint machine (review finding 7): when the
// orchestrator's VAD dies mid-capture, CloseCapture ends the speech — the
// capture finalizes as an end-of-speech ("silence") close with the audio
// buffered so far and NEVER auto-continues. The NaN sentinel path this
// replaces rode a pre-loss speech run through every cap close; the machine's
// Add semantics are unchanged (TestMachine_NaNAtCap_* still pins them) —
// the orchestrator simply stops being a caller that feeds NaN after a loss.

import "testing"

func TestMachine_CloseCapture_EndsSpeechAtLoss(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 40, 0.0) // idle: the ring wraps
	trigAt := tl.trig("dev-a", 0.7)
	_, sp := tl.feed("dev-a", 16, 1.0) // 512 ms of speech — run latched at chunk 8 (250 ms)
	expectQuiet(t, sp, "speech phase")

	// The VAD is lost: CloseCapture appends the chunk and closes the
	// capture as end-of-speech — the loss chunk is part of PostAudio.
	b := chunkBytes(tl.ctr)
	tl.ctr++
	ts := tl.ts
	tl.ts = tl.ts.Add(testStep)
	out := m.CloseCapture("dev-a", b, ts)
	if out.Closed == nil {
		t.Fatal("CloseCapture: no close on an in-flight capture")
	}
	if out.Continued {
		t.Error("CloseCapture: Continued = true, want false (an end-of-speech close never continues)")
	}
	u := out.Closed
	if u.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, FinalizedBySilence)
	}
	if !u.TriggeredAt.Equal(trigAt) {
		t.Errorf("TriggeredAt = %v, want the trigger ts %v", u.TriggeredAt, trigAt)
	}
	if len(u.PreAudio) != testRingBytes {
		t.Errorf("len(PreAudio) = %d, want %d (frozen ring)", len(u.PreAudio), testRingBytes)
	}
	// 16 speech chunks + the loss chunk = 17.
	if len(u.PostAudio) != 17*testChunkSize {
		t.Errorf("len(PostAudio) = %d, want %d", len(u.PostAudio), 17*testChunkSize)
	}
	// The device is idle afterwards: further chunks rotate the ring.
	_, quiet := tl.feed("dev-a", 8, 1.0)
	expectQuiet(t, quiet, "post-close idle")
}

func TestMachine_CloseCapture_Idle_RotatesRing(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	// No capture in flight: the zero Outcome, and the chunk lands in the
	// pre-roll ring — a later Trigger freezes exactly it.
	b := chunkBytes(tl.ctr)
	tl.ctr++
	out := m.CloseCapture("dev-a", b, tl.ts)
	if out.Closed != nil || out.Cancelled || out.Provisional || out.Resumed {
		t.Fatalf("idle CloseCapture = %+v, want the zero Outcome", out)
	}
	tl.ts = tl.ts.Add(testStep)
	tl.trig("dev-a", 0.5)
	_, outs := tl.feed("dev-a", 2, 0.0)
	expectQuiet(t, outs, "post-trigger pre-cap")

	// The capture is open but silent (2 chunks at prob 0.0 — no speech
	// latched): a VAD loss CANCELS it instead of finalizing a pre-roll-only
	// utterance, and the ring chunk survives for the next trigger.
	b2 := chunkBytes(tl.ctr)
	tl.ctr++
	out2 := m.CloseCapture("dev-a", b2, tl.ts)
	if !out2.Cancelled || out2.Closed != nil {
		t.Fatalf("CloseCapture on a never-started capture = %+v, want Cancelled", out2)
	}
	tl.ts = tl.ts.Add(testStep)
	tl.trig("dev-a", 0.5)
	_, outs2 := tl.feed("dev-a", 16, 1.0) // speech latches (as in the loss test)
	expectQuiet(t, outs2, "speech phase")
	tl.ts = tl.ts.Add(testStep)
	b3 := chunkBytes(tl.ctr)
	tl.ctr++
	out3 := m.CloseCapture("dev-a", b3, tl.ts)
	if out3.Closed == nil {
		t.Fatal("expected a close after latched speech")
	}
	if len(out3.Closed.PreAudio) != testChunkSize {
		t.Errorf("len(PreAudio) = %d, want %d (the ring held only the idle CloseCapture chunk)",
			len(out3.Closed.PreAudio), testChunkSize)
	}
}

func TestMachine_CloseCapture_NeverContinuesEvenAtCap(t *testing.T) {
	// The contrast pin: Add's cap close on an active speech run with an
	// UNLIMITED budget re-arms (Continued). CloseCapture must NOT — the
	// lost VAD ends the capture regardless of what the cap would have done,
	// which is what bounds the review's runaway (7 closes, 6 continued).
	m := New(testConfig()) // MaxAutoContinuations 0 = unlimited
	tl := newTL(m)

	tl.trig("dev-a", 0.7)
	_, sp := tl.feed("dev-a", 937, 1.0) // 937 chunks = 959488 B < cap 960000; run latched
	expectQuiet(t, sp, "pre-cap speech")

	// One more chunk would cross the cap (938 × 1024 = 960512 B ≥ 960000)
	// — fed through CloseCapture it closes as end-of-speech, not cap+continue.
	b := chunkBytes(tl.ctr)
	tl.ctr++
	out := m.CloseCapture("dev-a", b, tl.ts)
	if out.Closed == nil {
		t.Fatal("CloseCapture: no close at cap-adjacent speech")
	}
	if out.Continued {
		t.Error("Continued = true, want false (a lost VAD ends the capture; it never auto-continues)")
	}
	if out.Closed.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q", out.Closed.FinalizedBy, FinalizedBySilence)
	}
	if len(out.Closed.PostAudio) != 938*testChunkSize {
		t.Errorf("len(PostAudio) = %d, want %d", len(out.Closed.PostAudio), 938*testChunkSize)
	}
}
