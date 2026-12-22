package orchestrator

// Speculative soft-close seam: the endpoint machine's Provisional/Resumed
// outcomes surface as speech_soft_closed / speech_resumed bus events,
// published from the device-pipeline goroutine with the streaming session's
// segment id in Metadata["seg"] ("" / absent on the buffered path). The
// authoritative speech_detected still follows: the soft close never retires
// the exchange.

import (
	"testing"
	"time"

	"audioserver/internal/events"
)

// specConfig is testConfig with the speculative knob set.
func specConfig(spec float64) Config {
	c := testConfig()
	c.Endpoint.SpeculativeCloseSeconds = spec
	return c
}

// buildSpec wires an Orchestrator like buildStreams but with a custom
// endpoint config (the speculative knob).
func buildSpec(t *testing.T, factory StreamFactory, probs []float32, tr *fakeTranscriber, spec float64) *harness {
	t.Helper()
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	log := &callLog{}
	vads := &vadTracker{}
	cfg := specConfig(spec)
	var id Identifier
	o := New(cfg, store, bus, triggerFirstWW(), vads.factory(probs), tr, id, nil, factory)
	t.Cleanup(o.Shutdown)
	return &harness{orch: o, store: store, rec: rec, log: log, ww: nil, vads: vads, tr: tr}
}

// specProbs: 3 frames of speech (latch), 2 frames of silence (provisional),
// 3 frames of resumed speech (sustained >= MinSpeechMS), then silence to the
// authoritative close. Frame 0 is idle (chunks rotate, probs unconsumed);
// capture chunks start at frame 1.
func specProbs(resume bool) []float32 {
	probs := make([]float32, 24)
	for i := range probs {
		switch {
		case i < 6:
			probs[i] = 0.9 // speech (latch at frame 3)
		case i < 10:
			probs[i] = 0.1 // silence (provisional at frame 5)
		case i < 16 && resume:
			probs[i] = 0.9 // resumed speech (Resumed at frame 8)
		case i < 16:
			probs[i] = 0.1 // blip too short: stays silence
		default:
			probs[i] = 0.1 // closing silence
		}
	}
	return probs
}

func TestOrchestrator_Speculative_PublishesSoftClosedThenResumed(t *testing.T) {
	tr := &fakeTranscriber{log: &callLog{}}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishText = "streamed transcript"
		s.seg = "seg-42"
	}}
	h := buildSpec(t, factory, specProbs(true), tr, 0.05)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 12, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	_ = sd
	soft := h.rec.ofType("speech_soft_closed")
	res := h.rec.ofType("speech_resumed")
	if len(soft) != 1 {
		t.Fatalf("speech_soft_closed count = %d, want 1 (events: %v)", len(soft), h.rec.all())
	}
	if len(res) != 1 {
		t.Fatalf("speech_resumed count = %d, want 1 (events: %v)", len(res), h.rec.all())
	}
	// Order: soft close before resume before the authoritative close.
	si, ri, di := -1, -1, -1
	all := h.rec.all()
	for i, e := range all {
		if e.EventType == "speech_soft_closed" && si < 0 {
			si = i
		}
		if e.EventType == "speech_resumed" && ri < 0 {
			ri = i
		}
		if e.EventType == "speech_detected" && di < 0 {
			di = i
		}
	}
	if !(si < ri && ri < di) {
		t.Fatalf("event order wrong: soft_closed %d, resumed %d, speech_detected %d", si, ri, di)
	}
	for _, e := range []events.Event{soft[0], res[0]} {
		if e.DeviceID != "cam_1" {
			t.Errorf("%s device = %q, want cam_1", e.EventType, e.DeviceID)
		}
		if got := e.Metadata["seg"]; got != "seg-42" {
			t.Errorf("%s metadata seg = %v, want %q", e.EventType, got, "seg-42")
		}
	}
	// The capture stayed open: the authoritative close still happened with
	// the streamed transcript.
	if sd.Transcription == nil || *sd.Transcription != "streamed transcript" {
		t.Errorf("transcription = %v, want %q", sd.Transcription, "streamed transcript")
	}
}

func TestOrchestrator_Speculative_BlipNoResumed(t *testing.T) {
	tr := &fakeTranscriber{log: &callLog{}}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishText = "streamed transcript"
	}}
	h := buildSpec(t, factory, specProbs(false), tr, 0.05)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 12, t0)

	sd := h.rec.waitFor(t, "speech_detected")
	if len(h.rec.ofType("speech_soft_closed")) != 1 {
		t.Errorf("speech_soft_closed count = %d, want 1", len(h.rec.ofType("speech_soft_closed")))
	}
	if got := h.rec.ofType("speech_resumed"); len(got) != 0 {
		t.Errorf("speech_resumed count = %d, want 0 for a sub-MinSpeechMS blip", len(got))
	}
	if sd.Transcription == nil || *sd.Transcription != "streamed transcript" {
		t.Errorf("transcription = %v, want %q", sd.Transcription, "streamed transcript")
	}
}

func TestOrchestrator_Speculative_KnobOff_NoSoftCloseEvents(t *testing.T) {
	tr := &fakeTranscriber{log: &callLog{}}
	factory := &fakeStreamFactory{prepare: func(s *fakeStreamSession) {
		s.finishText = "streamed transcript"
	}}
	h := buildSpec(t, factory, detectionProbs(), tr, 0)

	t0 := time.Now()
	feed(h.orch, "cam_1", 8, 0x01, t0)

	h.rec.waitFor(t, "speech_detected")
	if got := h.rec.ofType("speech_soft_closed"); len(got) != 0 {
		t.Errorf("speech_soft_closed count = %d, want 0 with the knob off", len(got))
	}
	if got := h.rec.ofType("speech_resumed"); len(got) != 0 {
		t.Errorf("speech_resumed count = %d, want 0 with the knob off", len(got))
	}
}

func TestOrchestrator_Speculative_BufferedPath_NoSeg(t *testing.T) {
	// No stream factory: the buffered path still publishes the soft close,
	// with no seg metadata (the streamer cannot pair it — it ignores it).
	tr := &fakeTranscriber{log: &callLog{}}
	h := buildSpec(t, nil, specProbs(true), tr, 0.05)

	t0 := time.Now()
	feedVaried(h.orch, "cam_1", 12, t0)

	h.rec.waitFor(t, "speech_detected")
	soft := h.rec.ofType("speech_soft_closed")
	if len(soft) != 1 {
		t.Fatalf("speech_soft_closed count = %d, want 1", len(soft))
	}
	if _, ok := soft[0].Metadata["seg"]; ok {
		t.Errorf("buffered path published seg metadata %v, want none", soft[0].Metadata["seg"])
	}
}
