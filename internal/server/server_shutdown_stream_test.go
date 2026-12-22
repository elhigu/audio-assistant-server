package server

// Shutdown-ordering test for the streamer fix: BeginStop must cancel the
// streamer's stop context BEFORE Orch.Shutdown joins the detection worker.
//
// The join is made sensitive to that ordering with the REAL mechanism, not a
// stand-in: a fake-seam orchestrator drives one real detection whose worker
// publishes speech_detected synchronously on its own goroutine, and the
// streamer's handler does a blocking-with-stopCtx send into the depth-8
// close queue. With the queue full behind a gated (slow) agent and stopCtx
// still live, that publish cannot finish — so Orch.Shutdown's worker join
// can only return once stopCtx is cancelled. The test therefore pins
// cancel-before-JOIN-ENTRY: moving BeginStop after Orch.Shutdown (or leaving
// it inside streamer.Stop, the pre-fix shape) wedges the join and the
// bounded wait below fails. The captured "shutdown abandoned a queued
// close" Warn proves the blocked publish took the stopCtx branch, i.e. the
// cancel landed while the join was waiting on the worker.

import (
	"bytes"
	"errors"
	"log/slog"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/endpoint"
	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
	"audioserver/internal/orchestrator"
	"audioserver/internal/vad"
	"audioserver/internal/wakeword"
)

// shutdownProbeTranscript is the fake STT transcript for the driven
// detection — non-empty and distinct from stt.FallbackTranscript so the
// streamer's speech branch takes the blocking-close path.
const shutdownProbeTranscript = "shutdown probe transcript"

const (
	shutdownTestFrameSize = 2048 // 2 whole 1024-byte VAD chunks
	shutdownTestFrameStep = 80 * time.Millisecond
)

// shutdownFakeWW triggers on the first call only (a second Trigger would
// restart the capture and never close it), then scores idle.
type shutdownFakeWW struct {
	mu    sync.Mutex
	calls int
}

func (w *shutdownFakeWW) Process(_ []byte, _ string) (wakeword.Result, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.calls++
	if w.calls == 1 {
		return wakeword.Result{Phrase: "Hey Jarvis", Score: 0.9, Triggered: true}, nil
	}
	return wakeword.Result{Phrase: "Hey Jarvis", Score: 0.1}, nil
}

// shutdownFakeVAD replays a synthetic probability timeline (six speech
// chunks, then six silence chunks close the utterance); chunks past the end
// reuse the last probability. It enforces the real 512-sample contract.
type shutdownFakeVAD struct {
	mu    sync.Mutex
	probs []float32
	idx   int
}

func (v *shutdownFakeVAD) Reset() {}

func (v *shutdownFakeVAD) Process(chunk []int16) (float32, error) {
	if len(chunk) != 512 {
		return 0, errors.New("vad: chunk must be exactly 512 samples")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.idx >= len(v.probs) {
		return v.probs[len(v.probs)-1], nil
	}
	p := v.probs[v.idx]
	v.idx++
	return p, nil
}

func (v *shutdownFakeVAD) Close() error { return nil }

func shutdownVADFactory() orchestrator.VADFactory {
	return func() (vad.VAD, error) {
		probs := make([]float32, 12)
		for i := range probs {
			if i < 6 {
				probs[i] = 0.9
			} else {
				probs[i] = 0.1
			}
		}
		return &shutdownFakeVAD{probs: probs}, nil
	}
}

type shutdownFakeTranscriber struct{}

func (tr *shutdownFakeTranscriber) Transcribe(_ []byte) (string, error) {
	return shutdownProbeTranscript, nil
}

func shutdownTestOrchConfig() orchestrator.Config {
	return orchestrator.Config{
		Phrase: "Hey Jarvis",
		Endpoint: endpoint.Config{
			PreRollSeconds:          0.1, // ring = 3200 B
			MinSpeechMS:             100,
			SilenceThresholdSeconds: 0.1,
			MaxUtteranceSeconds:     5,
			MaxWaitForSpeechSeconds: 2,
			VadThreshold:            0.5,
			SampleRate:              16000,
		},
		SpeakerThreshold: 0.8,
	}
}

func TestShutdown_StreamerCancel_BeforeOrchestratorJoin(t *testing.T) {
	fake := newFakeHermes(t)
	gate := make(chan struct{}) // never closed by the body: only ctx cancels
	fake.gate = gate            // set before Build: no request can arrive earlier
	srv := newServer(t, streamingConfig(t, fake, nil))
	// LIFO: runs before the harness's srv.Shutdown cleanup. The gate close
	// frees the fake handlers; streamer.Stop cancels stopCtx so the blocked
	// detection publish (if the assertions failed with the join wedged) can
	// never leave cleanup hanging on the in-progress shutdownOnce.
	t.Cleanup(func() {
		close(gate)
		srv.streamer.Stop()
	})
	if srv.streamer == nil {
		t.Fatal("streamer nil with streaming fully configured — precondition broken")
	}

	// Steer mode (the pinned default): lock one piece so the worker calls
	// StartRun — the gated fake blocks it (the slow agent).
	srv.streamer.OnPartial("x. b c d")
	srv.streamer.OnPartial("x. b c d e")
	// the worker is now gated inside the POST /runs handler (the steer
	// session-opening run's wire input folds in the framing preamble)
	fake.waitForRun(t, llmrelay.SteerStartInput("x."))

	// Fill the depth-8 close queue: the worker is gated, nothing drains.
	for range 8 {
		text := "filler transcript"
		srv.Bus.Publish(events.Event{
			EventType:     "speech_detected",
			Transcription: &text,
		})
	}

	// Swap in a fake-seam orchestrator over the REAL store/bus and drive one
	// detection through it. The detection worker's speech_detected publish
	// runs synchronously on the worker goroutine and blocks in the streamer's
	// onEvent: the queue is full and stopCtx is still live, so the publish is
	// pinned until the cancel. That worker is exactly what Orch.Shutdown
	// joins — the join is now sensitive to the cancel ordering.
	old := srv.Orch
	orch := orchestrator.New(shutdownTestOrchConfig(), srv.Store, srv.Bus,
		&shutdownFakeWW{}, shutdownVADFactory(), &shutdownFakeTranscriber{},
		nil, nil, nil)
	srv.Orch = orch
	t.Cleanup(old.Shutdown)

	t0 := time.Now()
	pcm := bytes.Repeat([]byte{0x01}, shutdownTestFrameSize)
	for i := range 8 {
		orch.OnFrame(audio.Frame{
			DeviceID:   "udp_primary",
			Timestamp:  t0.Add(time.Duration(i) * shutdownTestFrameStep),
			PCM16:      pcm,
			SampleRate: 16000,
			Channels:   1,
			SourceKind: "udp",
		})
	}

	// store.AddEvent runs BEFORE bus.Publish, so the stored detection proves
	// the publish started; with the queue full and stopCtx live it cannot
	// finish — the worker is wedged in the send until the cancel.
	waitFor(t, "detection publish to start", func() bool {
		for _, e := range srv.Store.RecentEventsNewestFirst(20) {
			if e.EventType == "speech_detected" && e.Transcription != nil &&
				*e.Transcription == shutdownProbeTranscript {
				return true
			}
		}
		return false
	})

	// Capture the Warn the abandon path logs: its presence proves the blocked
	// publish was released by the stopCtx branch (not by the queue draining),
	// i.e. the cancel landed while the join was waiting on the worker.
	cap := &logCapture{}
	prev := slog.Default()
	slog.SetDefault(slog.New(cap))
	done := make(chan struct{})
	go func() {
		defer close(done)
		srv.Shutdown()
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		slog.SetDefault(prev)
		t.Fatal("Shutdown hung behind the orchestrator join — BeginStop must cancel stopCtx BEFORE Orch.Shutdown")
	}
	slog.SetDefault(prev)
	if cap.count("llm stream: shutdown abandoned a queued close") == 0 {
		t.Error("the blocked detection publish never took the stopCtx branch — shutdown ordering broken")
	}
}
