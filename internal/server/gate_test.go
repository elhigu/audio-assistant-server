package server

// playbackGate half-duplex test: once an utterance's first chunk has been
// enqueued, the queue's Active() alone CANNOT see the synthesis gaps
// between its later sentence chunks — Speaking() (true from the first
// Enqueue to the final chunk's terminal callback) holds the mic closed
// across them. Before the first Enqueue the gate is deliberately OPEN
// (finding 11: no audio exists yet, so the deaf window would be pure loss).
// No sockets, no real PortAudio, no network.

import (
	"context"
	"sync"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/playback"
	"audioserver/internal/speakback"
	"audioserver/internal/telemetry"
)

// gateFakeSpeaker plays instantly and records what reached it.
type gateFakeSpeaker struct {
	mu    sync.Mutex
	plays int
}

func (f *gateFakeSpeaker) Open() error { return nil }
func (f *gateFakeSpeaker) Close()      {}
func (f *gateFakeSpeaker) Play(context.Context, []byte, int) error {
	f.mu.Lock()
	f.plays++
	f.mu.Unlock()
	return nil
}
func (f *gateFakeSpeaker) got() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.plays
}

func TestPlaybackGate_SpeakingHoldsGateDuringSynthGap(t *testing.T) {
	bus := events.NewBus()
	sp := &gateFakeSpeaker{}
	// Chunk 3's synthesis blocks until the test releases it: the utterance
	// is mid-flight (chunks 1–2 already enqueued and played) while the
	// queue goes idle — the gate must stay closed on Speaking() alone.
	synthStarted := make(chan struct{}, 1)
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseNow := func() { releaseOnce.Do(func() { close(release) }) }
	var synthCalls int
	svc := speakback.New(speakback.Config{
		Enabled:    true,
		WakePhrase: "Hey Jarvis",
		Synthesize: func(context.Context, string, int) ([]byte, int, error) {
			synthCalls++
			if synthCalls == 3 {
				select {
				case synthStarted <- struct{}{}:
				default:
				}
				<-release
			}
			return []byte("0123"), 44100, nil
		},
		Recorder: telemetry.NewRecorder(),
		Bus:      bus,
	})
	q := playback.NewQueue(sp,
		playback.WithOnSuperseded(svc.OnSuperseded),
		playback.WithOnFailed(svc.OnFailed),
		playback.WithOnPlayed(svc.OnPlayed),
	)
	svc.SetQueue(q)
	svc.Start()
	t.Cleanup(func() {
		releaseNow()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		_ = svc.Stop(ctx)
		_ = q.Stop(ctx)
	})
	gate := playbackGate{q: q, svc: svc}

	bus.Publish(events.Event{
		EventType:     "agent_reply",
		Timestamp:     time.Now(),
		DeviceID:      "mic-1",
		Transcription: strPtr("[SAY]Alpha one. Bravo two. Charlie three. Delta four.[/SAY]"),
	})

	// Wait until the third chunk's synthesis is blocked inside the spy.
	select {
	case <-synthStarted:
	case <-time.After(2 * time.Second):
		t.Fatal("chunk 3 synthesis never started")
	}
	// The first chunks played; the queue can be idle while the utterance
	// is still synthesizing. Once it IS idle, Speaking() alone must hold
	// the gate closed.
	deadline := time.Now().Add(2 * time.Second)
	for q.Active() && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if !gate.Paused("mic-1") {
		t.Error("gate open during the inter-chunk synthesis gap (Speaking() not holding it)")
	}
	releaseNow()
	// After the last chunk plays, the gate reopens.
	deadline = time.Now().Add(2 * time.Second)
	for (gate.Paused("mic-1") || sp.got() < 4) && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	if sp.got() < 4 {
		t.Fatalf("only %d chunks played, want 4", sp.got())
	}
	if gate.Paused("mic-1") {
		t.Error("gate still closed after the utterance completed")
	}
}

func strPtr(s string) *string { return &s }
