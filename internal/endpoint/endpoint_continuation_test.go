package endpoint

// Cap-continuation tests: a monologue longer than MaxUtteranceSeconds must
// NOT lose everything past the cap. When the CAP force-closes an utterance
// while a sustained speech run is active at the closing chunk, the machine
// re-arms capture in the SAME Add call (Outcome.Continued): segment 2
// starts at the chunk AFTER the closing chunk with NO pre-roll (zero gap,
// zero overlap — a pre-roll would duplicate boundary words across the two
// transcripts), carrying TriggeredAt = the closing chunk's ts, the score,
// and the ongoing speech run. Silence closes and cancels never continue.
// A per-Trigger-chain runaway guard (Config.MaxAutoContinuations, 0 =
// unlimited) bounds the auto-continuations; every wakeword Trigger resets
// the counter.

import (
	"bytes"
	"math"
	"testing"
	"time"
)

// capChunkBytes derives the post-trigger byte length of a cap close from the
// standard test config (30 s cap → first index whose (i+1)×1024 bytes reach
// 960000 B is index 937; 938 × 1024 = 960512 B).
const capChunkIndex = 937

// TestMachine_CapWithActiveSpeechRun_Continues: 35 s of continuous speech
// (prob 1.0 per 32 ms chunk). Segment 1 closes at exactly 30 s of
// post-trigger audio with FinalizedBy "cap" and Continued=true; capture is
// re-armed automatically; 2 s of silence then closes segment 2 with
// FinalizedBy "silence" and Continued=false. The anti-duplication pin:
// segment1.PostAudio ++ segment2.PostAudio equals EVERY post-trigger frame
// with NO gap and NO overlap.
func TestMachine_CapWithActiveSpeechRun_Continues(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	idle, _ := tl.feed("dev-a", 40, 0.0) // 1.28 s idle: ring wraps, keeps newest 32000 B
	trigAt := tl.trig("dev-a", 0.7)
	postMark := len(tl.all)

	// 1000 speech chunks (32 s). Segment 1 closes at index 937.
	_, speechOuts := tl.feed("dev-a", 1000, 1.0)
	// Segment 2 accumulated speech indices 938..999 (62 chunks); now 2 s of
	// silence closes it at silence chunk 63 (run 2016 ms >= 2000 ms).
	_, silOuts := tl.feed("dev-a", 70, 0.0)

	// Segment 1: the cap close with Continued=true.
	if speechOuts[capChunkIndex].Closed == nil {
		t.Fatalf("no cap close at index %d in the speech phase", capChunkIndex)
	}
	for i, o := range speechOuts {
		if i != capChunkIndex && (o.Closed != nil || o.Cancelled) {
			t.Fatalf("unexpected outcome at speech chunk %d", i)
		}
	}
	u1 := speechOuts[capChunkIndex].Closed
	if !speechOuts[capChunkIndex].Continued {
		t.Error("segment 1 Continued = false, want true (sustained speech run active at the cap)")
	}
	if u1.FinalizedBy != FinalizedByCap {
		t.Errorf("segment 1 FinalizedBy = %q, want %q", u1.FinalizedBy, FinalizedByCap)
	}
	if !u1.TriggeredAt.Equal(trigAt) {
		t.Errorf("segment 1 TriggeredAt = %v, want trigger ts %v", u1.TriggeredAt, trigAt)
	}
	if u1.WakewordScore != 0.7 {
		t.Errorf("segment 1 WakewordScore = %v, want 0.7", u1.WakewordScore)
	}
	if len(u1.PreAudio) != testRingBytes {
		t.Errorf("segment 1 len(PreAudio) = %d, want %d (frozen ring)", len(u1.PreAudio), testRingBytes)
	}
	if !bytes.Equal(u1.PreAudio, idle[len(idle)-testRingBytes:]) {
		t.Error("segment 1 PreAudio != frozen pre-roll ring")
	}
	if len(u1.PostAudio) != (capChunkIndex+1)*testChunkSize {
		t.Errorf("segment 1 len(PostAudio) = %d, want %d", len(u1.PostAudio), (capChunkIndex+1)*testChunkSize)
	}

	// Segment 2: closes on trailing silence, Continued=false.
	expectQuiet(t, silOuts[:testSilenceChunk], "segment 2 pre-close silence")
	if silOuts[testSilenceChunk].Closed == nil {
		t.Fatal("expected segment 2 silence close at silence chunk 63")
	}
	u2 := silOuts[testSilenceChunk].Closed
	if u2.FinalizedBy != FinalizedBySilence {
		t.Errorf("segment 2 FinalizedBy = %q, want %q", u2.FinalizedBy, FinalizedBySilence)
	}
	if silOuts[testSilenceChunk].Continued {
		t.Error("segment 2 Continued = true, want false (silence closes never continue)")
	}
	// Decision #1: triggerAt = the closing chunk's ts, score carried, and
	// segment 2 is MID-utterance → its PreAudio is nil (no pre-roll).
	wantSeg2Trigger := trigAt.Add(time.Duration(capChunkIndex) * testStep)
	if !u2.TriggeredAt.Equal(wantSeg2Trigger) {
		t.Errorf("segment 2 TriggeredAt = %v, want closing chunk ts %v", u2.TriggeredAt, wantSeg2Trigger)
	}
	if u2.WakewordScore != 0.7 {
		t.Errorf("segment 2 WakewordScore = %v, want 0.7 (carried from the wakeword)", u2.WakewordScore)
	}
	if u2.PreAudio != nil {
		t.Errorf("segment 2 PreAudio = %d bytes, want nil (mid-utterance continuation must NOT duplicate boundary words)", len(u2.PreAudio))
	}
	// Segment 2 PostAudio: speech indices 938..999 (62 chunks) + closing
	// silence through index 63 (64 chunks) = 126 chunks.
	if len(u2.PostAudio) != (62+testSilenceChunk+1)*testChunkSize {
		t.Errorf("segment 2 len(PostAudio) = %d, want %d", len(u2.PostAudio), (62+testSilenceChunk+1)*testChunkSize)
	}

	// THE ANTI-DUPLICATION PIN: seg1.PostAudio ++ seg2.PostAudio == every
	// post-trigger byte, in order — no gap, no overlap.
	joined := append(append([]byte(nil), u1.PostAudio...), u2.PostAudio...)
	want := tl.since(postMark)[:(capChunkIndex+1+62+testSilenceChunk+1)*testChunkSize]
	if !bytes.Equal(joined, want) {
		t.Errorf("seg1.PostAudio ++ seg2.PostAudio (%d B) != post-trigger stream (%d B): gap or overlap at the cap boundary", len(joined), len(want))
	}
	if bytes.Equal(u1.PostAudio[len(u1.PostAudio)-testChunkSize:], u2.PostAudio[:testChunkSize]) {
		t.Error("boundary chunks overlap — the closing chunk was emitted twice")
	}
}

// TestMachine_CapDuringSilenceRun_SilenceWins: probability drops to 0.0
// with the cap crossing on the SAME chunk the 2.0 s silence run crosses —
// the silence close wins (the ordering already exists in Add: silence is
// checked before the cap). Continued=false; the device goes back to idle.
func TestMachine_CapDuringSilenceRun_SilenceWins(t *testing.T) {
	m := New(testConfig())
	tl := newTL(m)

	tl.feed("dev-a", 40, 0.0)
	tl.trig("dev-a", 0.6)

	// 874 speech chunks (27.968 s), then silence. The silence run crosses
	// 2.0 s at silence chunk 63 = post-trigger index 937 — the very chunk
	// where the cap (960000 B, first reached at 938 chunks) also fires.
	const speechChunks = 874
	_, spOuts := tl.feed("dev-a", speechChunks, 0.9)
	expectQuiet(t, spOuts, "speech phase")
	_, silOuts := tl.feed("dev-a", 70, 0.0)

	expectQuiet(t, silOuts[:testSilenceChunk], "silence run before the crossing")
	if silOuts[testSilenceChunk].Closed == nil {
		t.Fatal("expected the silence close at silence chunk 63")
	}
	u := silOuts[testSilenceChunk].Closed
	if u.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q (silence is checked before the cap)", u.FinalizedBy, FinalizedBySilence)
	}
	if silOuts[testSilenceChunk].Continued {
		t.Error("Continued = true, want false (silence closes never continue)")
	}
	// Exactly one close in the whole timeline, and the device is idle
	// afterwards (frames rotate the ring again).
	if n := countClosed(spOuts, silOuts); n != 1 {
		t.Errorf("close count = %d, want 1", n)
	}
	_, tailOuts := tl.feed("dev-a", 8, 0.0)
	expectQuiet(t, tailOuts, "post-close idle")
}

// TestMachine_CapWithoutSustainedSpeech_NoContinue: the cap fires with
// speechStarted FALSE (no sustained run — single-chunk flaps only), so the
// continuation condition is false and the device goes back to idle.
//
// Construction: with the standard max-wait (10 s) a never-latching capture
// cancels long before the 30 s cap, so the cap is reached by keeping max-
// wait ABOVE the cap (60 s) and flapping speech/silence every chunk: a
// speech run never reaches MinSpeechMS (never latches) and a silence run
// never reaches 2.0 s (never silence-closes) — the only outcome left is
// the cap at index 937, which lands on a silence chunk with a zeroed
// speechRunStart.
func TestMachine_CapWithoutSustainedSpeech_NoContinue(t *testing.T) {
	cfg := testConfig()
	cfg.MaxWaitForSpeechSeconds = 60.0 // keep the cancel away from the cap
	m := New(cfg)
	tl := newTL(m)

	tl.feed("dev-a", 10, 0.0)
	tl.trig("dev-a", 0.8)

	// Alternate speech/silence single-chunk flaps to the cap.
	const feedN = 940
	for i := 0; i < feedN; i++ {
		prob := float32(0.0)
		if i%2 == 0 {
			prob = 0.9
		}
		b := chunkBytes(tl.ctr)
		tl.ctr++
		tl.all = append(tl.all, b...)
		o := m.Add("dev-a", b, tl.ts, prob)
		if i < capChunkIndex && (o.Closed != nil || o.Cancelled) {
			t.Fatalf("unexpected outcome at flap chunk %d", i)
		}
		if i == capChunkIndex {
			if o.Closed == nil {
				t.Fatalf("expected the cap close at flap chunk %d", capChunkIndex)
			}
			if o.Closed.FinalizedBy != FinalizedByCap {
				t.Errorf("FinalizedBy = %q, want %q", o.Closed.FinalizedBy, FinalizedByCap)
			}
			if o.Continued {
				t.Error("Continued = true, want false (no sustained speech run at the cap)")
			}
		}
		if i > capChunkIndex && (o.Closed != nil || o.Cancelled) {
			t.Fatalf("device must be idle after the no-continue cap close (chunk %d)", i)
		}
		tl.ts = tl.ts.Add(testStep)
	}
}

// smallCapConfig shrinks the cap to 1.0 s (32000 B → close at chunk index
// 31) so the continuation-limit chain runs fast, and pins the limit to 2.
func smallCapLimitConfig(limit int) Config {
	cfg := testConfig()
	cfg.MaxUtteranceSeconds = 1.0
	cfg.MaxAutoContinuations = limit
	return cfg
}

// TestMachine_ContinuationLimit_RunawayGuard: with MaxAutoContinuations =
// 2, a single Trigger chain auto-continues at most twice: cap close #1 →
// Continued=true, #2 → Continued=true, #3 → Continued=false (back to
// idle, today's behavior). A new wakeword Trigger resets the counter, so
// the next chain continues again.
func TestMachine_ContinuationLimit_RunawayGuard(t *testing.T) {
	m := New(smallCapLimitConfig(2))
	tl := newTL(m)

	const smallCapIdx = 31 // 32 × 1024 = 32768 B >= 32000 B

	tl.feed("dev-a", 10, 0.0)
	trigAt := tl.trig("dev-a", 0.5)

	// Chain cap closes #1 and #2: Continued=true, each re-arms.
	for seg := 1; seg <= 2; seg++ {
		_, outs := tl.feed("dev-a", 32, 0.9)
		expectQuiet(t, outs[:smallCapIdx], "pre-cap speech")
		if outs[smallCapIdx].Closed == nil {
			t.Fatalf("cap close #%d never fired", seg)
		}
		if !outs[smallCapIdx].Continued {
			t.Errorf("cap close #%d Continued = false, want true (limit 2 not reached)", seg)
		}
		if outs[smallCapIdx].Closed.FinalizedBy != FinalizedByCap {
			t.Errorf("cap close #%d FinalizedBy = %q, want %q", seg, outs[smallCapIdx].Closed.FinalizedBy, FinalizedByCap)
		}
		// Every continuation re-arms mid-utterance: nil pre-roll.
		if seg >= 2 && outs[smallCapIdx].Closed.PreAudio != nil {
			t.Errorf("cap close #%d PreAudio != nil", seg)
		}
	}
	// Cap close #3: the limit (2) is spent → Continued=false, idle.
	_, outs := tl.feed("dev-a", 32, 0.9)
	if outs[smallCapIdx].Closed == nil {
		t.Fatal("cap close #3 never fired")
	}
	if outs[smallCapIdx].Continued {
		t.Error("cap close #3 Continued = true, want false (MaxAutoContinuations=2 spent)")
	}
	expectQuiet(t, outs[smallCapIdx+1:], "post-limit idle")

	// A new wakeword Trigger resets the counter: the next chain continues.
	trig2 := tl.trig("dev-a", 0.9)
	if !trig2.After(trigAt) {
		t.Fatal("second trigger must advance the timeline")
	}
	_, outs = tl.feed("dev-a", 32, 0.9)
	if outs[smallCapIdx].Closed == nil {
		t.Fatal("post-reset cap close never fired")
	}
	if !outs[smallCapIdx].Continued {
		t.Error("post-reset cap close Continued = false, want true (Trigger resets the counter)")
	}
}

// TestMachine_TriggerDuringContinuation_KeepsNilPre: decision #5 — a
// wakeword Trigger arriving while a continuation capture is open restarts
// accumulation and KEEPS the frozen pre-roll; for a continuation the
// frozen pre-roll is nil (mid-utterance), so the restarted segment must
// decode with PreAudio == nil (no nil-deref, zero pre-roll bytes).
func TestMachine_TriggerDuringContinuation_KeepsNilPre(t *testing.T) {
	// Coherent geometry: cap 1.0 s (close at chunk 31), min speech 100 ms
	// (latches at speech chunk 4), silence threshold 0.1 s (closes at
	// silence chunk 4) — the restarted capture must close on silence well
	// before the 1 s cap.
	cfg := testConfig()
	cfg.MaxUtteranceSeconds = 1.0
	cfg.MinSpeechMS = 100
	cfg.SilenceThresholdSeconds = 0.1
	m := New(cfg) // MaxAutoContinuations 0 = unlimited
	tl := newTL(m)

	const (
		smallCapIdx    = 31 // 32 × 1024 = 32768 B >= 32000 B
		fastSilenceIdx = 4  // 4 × 32 = 128 ms >= 100 ms
	)
	tl.feed("dev-a", 10, 0.0)
	tl.trig("dev-a", 0.6)

	// Cap close with an active run → continuation segment 2 is open.
	_, outs := tl.feed("dev-a", 32, 0.9)
	if outs[smallCapIdx].Closed == nil || !outs[smallCapIdx].Continued {
		t.Fatal("expected a continued cap close")
	}

	// Wakeword mid-continuation: restarts accumulation, keeps frozenPre
	// (nil here), resets the run-length counters.
	t2 := tl.trig("dev-a", 0.7)
	_, spOuts := tl.feed("dev-a", 8, 0.9) // re-latch speechStarted at chunk 4 (128 ms)
	expectQuiet(t, spOuts, "restarted speech")
	_, silOuts := tl.feed("dev-a", 10, 0.0)
	expectQuiet(t, silOuts[:fastSilenceIdx], "restarted pre-close silence")
	if silOuts[fastSilenceIdx].Closed == nil {
		t.Fatal("expected the restarted capture to close on silence")
	}
	u := silOuts[fastSilenceIdx].Closed
	if u.FinalizedBy != FinalizedBySilence {
		t.Errorf("FinalizedBy = %q, want %q", u.FinalizedBy, FinalizedBySilence)
	}
	if !u.TriggeredAt.Equal(t2) {
		t.Errorf("TriggeredAt = %v, want the mid-continuation trigger %v", u.TriggeredAt, t2)
	}
	if u.PreAudio != nil {
		t.Errorf("PreAudio = %d bytes, want nil (continuation keeps the nil frozen pre-roll)", len(u.PreAudio))
	}
	// 8 speech + 5 silence chunks (through the closing one) = 13.
	if len(u.PostAudio) != (8+fastSilenceIdx+1)*testChunkSize {
		t.Errorf("len(PostAudio) = %d, want %d", len(u.PostAudio), (8+fastSilenceIdx+1)*testChunkSize)
	}
}

// TestMachine_NaNAtCap_NoAssertableSpeechRun: the cap still fires on an
// all-NaN capture (VAD broken from the start), and the continuation
// condition is FALSE — verified against the actual state: NaN skips the
// timing update entirely, so speechStarted never latches and
// speechRunStart stays zero. No active speech run can be asserted from
// NaN → no continuation, back to idle.
//
// The contrast case is pinned too (binding decision #1's condition is the
// STATE, `d.speechStarted && !d.speechRunStart.IsZero()`): when real
// speech latched a run BEFORE the VAD broke, the state still holds that
// un-reset run at the NaN cap close, so the machine DOES continue (bounded
// by MaxAutoContinuations). "Verify what the state actually is and pin
// it" — both states are pinned here.
func TestMachine_NaNAtCap_NoAssertableSpeechRun(t *testing.T) {
	nan := float32(math.NaN())
	cfg := testConfig()
	cfg.MaxWaitForSpeechSeconds = 60.0 // an all-NaN capture would otherwise cancel at 10 s
	m := New(cfg)
	tl := newTL(m)

	tl.feed("dev-a", 10, 0.0)
	tl.trig("dev-a", 0.5)

	// All-NaN to the cap: close fires at index 937, Continued=false.
	_, outs := tl.feed("dev-a", 940, nan)
	expectQuiet(t, outs[:capChunkIndex], "all-NaN pre-cap")
	if outs[capChunkIndex].Closed == nil {
		t.Fatalf("expected the cap to fire on an all-NaN capture at index %d", capChunkIndex)
	}
	if outs[capChunkIndex].Closed.FinalizedBy != FinalizedByCap {
		t.Errorf("FinalizedBy = %q, want %q", outs[capChunkIndex].Closed.FinalizedBy, FinalizedByCap)
	}
	if outs[capChunkIndex].Continued {
		t.Error("Continued = true, want false (no speech run was ever asserted from NaN)")
	}
	// State check: after the close the device is idle.
	_, idleOuts := tl.feed("dev-a", 8, nan)
	expectQuiet(t, idleOuts, "post-close idle")

	// Contrast: real speech latches a run, THEN the VAD breaks. At the NaN
	// cap close the state still holds speechStarted=true and a non-zero
	// speechRunStart (NaN neither advances nor resets timing) → the
	// binding condition continues. Segment 2 is re-armed and then closes
	// on trailing silence like any continuation.
	tl.trig("dev-a", 0.5)
	_, spOuts := tl.feed("dev-a", 32, 0.9) // latch speechStarted at chunk 8
	expectQuiet(t, spOuts, "latching speech")
	// Cap: 32 speech + k NaN, close when (32+k+1) chunks >= 938 → k = 905.
	const nanIdx = 905
	_, nanOuts := tl.feed("dev-a", 940, nan)
	expectQuiet(t, nanOuts[:nanIdx], "NaN-after-latch pre-cap")
	if nanOuts[nanIdx].Closed == nil {
		t.Fatalf("expected the cap close at NaN chunk %d", nanIdx)
	}
	if !nanOuts[nanIdx].Continued {
		t.Error("Continued = false, want true: the state holds the speech run latched before the VAD broke (binding decision #1 keys on the state)")
	}
	// Segment 2 re-armed: silence closes it (speechStarted carried over).
	_, silOuts := tl.feed("dev-a", 70, 0.0)
	expectQuiet(t, silOuts[:testSilenceChunk], "segment 2 pre-close silence")
	if silOuts[testSilenceChunk].Closed == nil {
		t.Fatal("expected segment 2 (post-NaN-continuation) to close on silence")
	}
	if silOuts[testSilenceChunk].Closed.FinalizedBy != FinalizedBySilence {
		t.Errorf("segment 2 FinalizedBy = %q, want %q", silOuts[testSilenceChunk].Closed.FinalizedBy, FinalizedBySilence)
	}
}
