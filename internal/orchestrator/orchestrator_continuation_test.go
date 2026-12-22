package orchestrator

// Cap-continuation tests at the orchestrator level. When the endpoint
// machine re-arms a cap-closed utterance (Outcome.Continued), the
// continuation segment is the SAME utterance and must keep streaming:
//
//   - a NEW wyoming stream session is created via the same factory path
//     as the Trigger block, so segment 2 gets LIVE partials; a factory
//     error keeps the existing Warn + buffered-path behavior;
//   - p.v.Reset() is NOT called (the continuation's VAD hidden state from
//     segment 1 is valid context — a deliberate deviation from "Reset per
//     capture");
//   - NO wakeword_detected is published (no wakeword happened); the 12-key
//     event contract is untouched;
//   - segment 2 closes end-to-end (silence) and publishes a normal
//     speech_detected with its own transcript.
//
// Timeline arithmetic (testConfig: cap 5 s = 160000 B → close at post-
// trigger chunk index 156; frame = 2 whole chunks, step 80 ms; min speech
// 100 ms; silence threshold 100 ms):
//
//	frame 0          : wakeword triggers (chunks rotate the ring; the VAD
//	                   is created lazily AFTER the chunk loop, so frame 0
//	                   carries NaN and is never streamed)
//	frames 1-78     : speech — 156 post-trigger chunks (indices 0..155)
//	frame 79 chunk 1: post-trigger index 156 → 157 × 1024 = 160768 B ≥
//	                   cap → segment 1 closes (FinalizedBy cap, Continued);
//	                   a NEW session is created for segment 2
//	frame 79 chunk 2: segment 2's first fed chunk (speech, run carried)
//	frames 80-81    : silence (segment 2 silence run 0-80 ms)
//	frame 82 chunk 1: silence run 160 ms ≥ 100 ms → segment 2 closes
//	                   (FinalizedBy silence, streams its final)
//	frames 83-84    : idle ring rotation

import (
	"bytes"
	"fmt"
	"log/slog"
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
)

// continuationProbs is the synthetic VAD timeline for the continuation
// flow: 158 speech chunks (frames 1-79) then silence (frames 80+; chunks
// past the end reuse the last probability). fakeVAD's Reset only counts —
// it never rewinds — so a spurious continuation Reset would NOT change the
// timeline, and the reset count itself is the assertion.
func continuationProbs() []float32 {
	p := make([]float32, 0, 178)
	for i := 0; i < 158; i++ {
		p = append(p, 0.9)
	}
	for i := 0; i < 20; i++ {
		p = append(p, 0.1)
	}
	return p
}

// segStreamFactory counts NewStream calls and hands out sessions labeled
// "segment N transcript" in creation order. failFrom (1-based) makes
// NewStream fail from that call number on (0 = never fail).
type segStreamFactory struct {
	mu       sync.Mutex
	calls    int
	sessions []*fakeStreamSession
	failFrom int
}

func (f *segStreamFactory) NewStream() (StreamSession, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls++
	if f.failFrom > 0 && f.calls >= f.failFrom {
		return nil, errTest
	}
	s := newFakeStreamSession()
	s.finishText = fmt.Sprintf("segment %d transcript", len(f.sessions)+1)
	f.sessions = append(f.sessions, s)
	return s, nil
}

func (f *segStreamFactory) created() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.sessions)
}

func (f *segStreamFactory) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

func (f *segStreamFactory) session(i int) *fakeStreamSession {
	f.mu.Lock()
	defer f.mu.Unlock()
	if i >= len(f.sessions) {
		return nil
	}
	return f.sessions[i]
}

// waitForSpeechCount polls until at least n speech_detected events exist
// and returns them in publish order.
func waitForSpeechCount(t *testing.T, rec *eventRecorder, n int) []events.Event {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		got := rec.ofType("speech_detected")
		if len(got) >= n {
			return got
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d speech_detected events (have %d of %d total)", n, len(got), len(rec.all()))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// continuationExpectedSegments is the expected post-trigger audio split at
// the cap: segment 1 = frames 1-78 whole + frame 79's first chunk;
// segment 2 = frame 79's second chunk + frames 80-81 whole + frame 82's
// first chunk. feedVaried tags frame i with fill byte i+1, so the expected
// streams are built from those tags.
func continuationExpectedSegments() (seg1, seg2 []byte) {
	for i := 1; i <= 78; i++ {
		seg1 = append(seg1, bytes.Repeat([]byte{byte(i + 1)}, testFrameSize)...)
	}
	seg1 = append(seg1, bytes.Repeat([]byte{80}, 1024)...) // frame 79, first chunk (closing)
	seg2 = append(seg2, bytes.Repeat([]byte{80}, 1024)...) // frame 79, second chunk
	seg2 = append(seg2, bytes.Repeat([]byte{81}, testFrameSize)...)
	seg2 = append(seg2, bytes.Repeat([]byte{82}, testFrameSize)...)
	seg2 = append(seg2, bytes.Repeat([]byte{83}, 1024)...) // frame 82, first chunk (closing)
	return seg1, seg2
}

func TestOrchestrator_CapContinuation_NewStreamNoResetNoWakewordEvent(t *testing.T) {
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	factory := &segStreamFactory{}
	h := buildStreamsFactory(t, factory, continuationProbs(), tr, triggerFirstWW())

	t0 := time.Now()
	feedVaried(h.orch, "cam_cont", 85, t0)

	// Both segments close end-to-end and publish speech_detected with the
	// LIVE stream's transcript (never the HTTP transcriber).
	sds := waitForSpeechCount(t, h.rec, 2)
	if len(sds) != 2 {
		t.Fatalf("speech_detected events = %d, want 2", len(sds))
	}
	if sds[0].Transcription == nil || *sds[0].Transcription != "segment 1 transcript" {
		t.Errorf("segment 1 transcription = %v, want %q", sds[0].Transcription, "segment 1 transcript")
	}
	if sds[1].Transcription == nil || *sds[1].Transcription != "segment 2 transcript" {
		t.Errorf("segment 2 transcription = %v, want %q (the continuation must stream, not silently fall back)", sds[1].Transcription, "segment 2 transcript")
	}
	for i, sd := range sds {
		if got := sd.Metadata["stt_path"]; got != "wyoming" {
			t.Errorf("segment %d stt_path = %v (%T), want %q", i+1, got, got, "wyoming")
		}
	}

	// TWO sessions: one at the Trigger, one at the continuation — the
	// continuation segment gets LIVE partials through its own session.
	if got := factory.created(); got != 2 {
		t.Fatalf("sessions created = %d, want 2 (Trigger + continuation)", got)
	}
	seg1Want, seg2Want := continuationExpectedSegments()
	s1 := factory.session(0)
	s2 := factory.session(1)
	if s1 == nil || s2 == nil {
		t.Fatal("missing session")
	}
	if got := concatChunks(s1.fedChunks()); !bytes.Equal(got, seg1Want) {
		t.Errorf("session 1 fed %d bytes, want segment 1's post-trigger audio (%d bytes)", len(got), len(seg1Want))
	}
	if got := concatChunks(s2.fedChunks()); !bytes.Equal(got, seg2Want) {
		t.Errorf("session 2 fed %d bytes, want segment 2's post-trigger audio (%d bytes) — zero gap, zero overlap", len(got), len(seg2Want))
	}
	if fin, can := s1.counts(); fin != 1 || can != 0 {
		t.Errorf("session 1 finish/cancel = %d/%d, want 1/0", fin, can)
	}
	if fin, can := s2.counts(); fin != 1 || can != 0 {
		t.Errorf("session 2 finish/cancel = %d/%d, want 1/0", fin, can)
	}

	// Segment geometry: segment 1 spans the trigger's 2048 B pre-roll and
	// 160768 B post; segment 2 is MID-utterance — nil pre-roll (0 bytes),
	// 6144 B post.
	if got := sds[0].Metadata["pre_audio_bytes"]; got != 2048 {
		t.Errorf("segment 1 pre_audio_bytes = %v (%T), want 2048", got, got)
	}
	if got := sds[0].Metadata["post_audio_bytes"]; got != 160768 {
		t.Errorf("segment 1 post_audio_bytes = %v (%T), want 160768", got, got)
	}
	if got := sds[1].Metadata["pre_audio_bytes"]; got != 0 {
		t.Errorf("segment 2 pre_audio_bytes = %v (%T), want 0 (nil frozen pre-roll)", got, got)
	}
	if got := sds[1].Metadata["post_audio_bytes"]; got != 6144 {
		t.Errorf("segment 2 post_audio_bytes = %v (%T), want 6144", got, got)
	}

	// NO second wakeword_detected: a continuation is not a wakeword.
	if got := h.rec.ofType("wakeword_detected"); len(got) != 1 {
		t.Errorf("wakeword_detected events = %d, want 1 (the continuation must not publish one)", len(got))
	}

	// VAD Reset NOT called again at the continuation: exactly one Reset
	// (the Trigger's) for the whole timeline, and no VAD re-creation.
	v := h.vads.last()
	if v == nil {
		t.Fatal("no VAD created")
	}
	if got := v.resetCount(); got != 1 {
		t.Errorf("VAD Reset calls = %d, want 1 (the continuation is the same utterance — segment 1's hidden state is valid context)", got)
	}
	if got := h.vads.created(); got != 1 {
		t.Errorf("VADs created = %d, want 1 (no re-creation at the continuation)", got)
	}

	// The HTTP transcriber NEVER runs: both transcripts came from the
	// streams' Finish (no double transcription).
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none", got)
	}
}

func TestOrchestrator_CapContinuation_FactoryError_BuffersSegment2(t *testing.T) {
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })

	log := &callLog{}
	var gotPCM []byte
	tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
		gotPCM = append([]byte(nil), pcm...)
		return "buffered continuation", nil
	}}
	// The factory succeeds for the Trigger's session and FAILS for the
	// continuation's: segment 2 must keep the existing Warn + buffered-path
	// behavior instead of losing the segment.
	factory := &segStreamFactory{failFrom: 2}
	hn := buildStreamsFactory(t, factory, continuationProbs(), tr, triggerFirstWW())

	t0 := time.Now()
	feedVaried(hn.orch, "cam_cont2", 85, t0)

	got := waitForSpeechCount(t, hn.rec, 2)
	// Segment 1 streamed (its session existed); segment 2 fell back.
	if got[0].Metadata["stt_path"] != "wyoming" {
		t.Errorf("segment 1 stt_path = %v, want %q", got[0].Metadata["stt_path"], "wyoming")
	}
	if got[1].Metadata["stt_path"] != "buffered" {
		t.Errorf("segment 2 stt_path = %v, want %q (factory error → buffered path)", got[1].Metadata["stt_path"], "buffered")
	}
	if got[1].Transcription == nil || *got[1].Transcription != "buffered continuation" {
		t.Errorf("segment 2 transcription = %v, want %q", got[1].Transcription, "buffered continuation")
	}
	if len(gotPCM) != 6144 {
		t.Errorf("fallback Transcribe got %d bytes, want 6144 (segment 2's PostAudio)", len(gotPCM))
	}
	// The factory was attempted twice (Trigger + continuation); only the
	// first session exists.
	if factory.callCount() != 2 || factory.created() != 1 {
		t.Errorf("factory calls/created = %d/%d, want 2/1", factory.callCount(), factory.created())
	}
	// The existing Warn surfaces (never log-only).
	if n := h.countWith("streaming session creation failed"); n != 1 {
		t.Errorf("stream-creation WARN logs = %d, want 1", n)
	}
}
