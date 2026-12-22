//go:build portaudio && cgo

// This file is part of package playback; see playback.go for the package
// doc. Build guard: the ONLY cgo surface of this package — it compiles
// only with `-tags portaudio` + cgo (the project's devShell provides
// PortAudio). Default builds, tests, and the gate never see it; the
// untagged stub (speaker_stub.go) is what tests exercise.
//
// Output is a PortAudio CALLBACK stream, deliberately NOT the
// OpenDefaultStream+WriteStream blocking form the plan sketched: the mic
// side's Task 17 runtime finding showed blocking portaudio calls against
// this stack's pipewire-routed device are NOT unblocked by Pa_AbortStream,
// so Stop() could never interrupt an in-flight Play. The callback form was
// verified prompt there (Abort+Close return in milliseconds); the audio
// thread pulls from a chunk channel with a hard timeout and fill-silence
// fallback, mirroring internal/audio/mic_portaudio.go.
package playback

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	pa "github.com/gordonklaus/portaudio"
)

const (
	speakerBlockSize   = 512
	speakerChannels    = 1
	speakerPushTimeout = 50 * time.Millisecond
	speakerStopJoin    = 2 * time.Second
	speakerDrainPoll   = 10 * time.Millisecond
)

var (
	paInitOnce sync.Once
	paInitErr  error
)

func initPortAudio() error {
	paInitOnce.Do(func() { paInitErr = pa.Initialize() })
	return paInitErr
}

// LocalSpeaker plays PCM16LE mono on the system default output device at
// SpeakerRate. One Play at a time (the Queue guarantees it).
type LocalSpeaker struct {
	mu     sync.Mutex
	stream *pa.Stream
	next   chan []int16
	stopCh chan struct{}
	rate   int
	// consumed counts chunks the callback has copied into an output block;
	// Play waits for it to reach the number of chunks it pushed, so the
	// tail of an utterance is actually audible before Play returns.
	consumed atomic.Int64
}

// NewLocalSpeaker constructs and opens the default output device. The
// returned Speaker is ready for Queue.Play.
func NewLocalSpeaker() (Speaker, error) {
	if err := initPortAudio(); err != nil {
		return nil, fmt.Errorf("playback: portaudio initialize: %w", err)
	}
	s := &LocalSpeaker{rate: SpeakerRate, next: make(chan []int16, 2048), stopCh: make(chan struct{})}
	if err := s.Open(); err != nil {
		return nil, err
	}
	return s, nil
}

// Open (re)opens the output stream at SpeakerRate. Reopening after Close
// installs a fresh stop channel.
func (s *LocalSpeaker) Open() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.stream != nil {
		return nil
	}
	select {
	case <-s.stopCh:
		s.stopCh = make(chan struct{})
	default:
	}
	dev, err := pa.DefaultOutputDevice()
	if err != nil {
		return fmt.Errorf("playback: no default output device: %w", err)
	}
	stream, err := pa.OpenStream(pa.StreamParameters{
		Output: pa.StreamDeviceParameters{
			Device:   dev,
			Channels: speakerChannels,
			Latency:  dev.DefaultHighOutputLatency,
		},
		SampleRate:      float64(s.rate),
		FramesPerBuffer: speakerBlockSize,
	}, func(out []int16) {
		// Audio thread: fill from the chunk channel or silence, never
		// blocking past the timeout (Pa_AbortStream waits for callbacks).
		for i := range out {
			out[i] = 0
		}
		select {
		case chunk := <-s.next:
			copy(out, chunk)
			s.consumed.Add(1)
		case <-s.stopCh:
		case <-time.After(speakerPushTimeout):
		}
	})
	if err != nil {
		return fmt.Errorf("playback: open output stream: %w", err)
	}
	if err := stream.Start(); err != nil {
		_ = stream.Close()
		return fmt.Errorf("playback: start output stream: %w", err)
	}
	s.stream = stream
	return nil
}

// Close aborts and closes the stream. Idempotent; the abort errors are
// ignored and a failed close at shutdown is not actionable (Speaker.Close
// returns nothing).
func (s *LocalSpeaker) Close() {
	s.mu.Lock()
	stream := s.stream
	if stream == nil {
		s.mu.Unlock()
		return
	}
	s.stream = nil
	close(s.stopCh) // wakes the in-flight callback's select
	s.mu.Unlock()
	_ = stream.Abort()
	_ = stream.Close()
}

// Play converts PCM16LE to interleaved int16 (resampling to SpeakerRate
// when needed) and pushes it to the output callback in block chunks,
// honouring ctx cancellation between chunks. It then blocks until the
// callback has consumed the last chunk, so the audio tail is audible
// before Play returns.
func (s *LocalSpeaker) Play(ctx context.Context, pcm []byte, sampleRate int) error {
	samples := pcmToInt16(pcm)
	if sampleRate != s.rate {
		samples = pcmToInt16(ResamplePCM16(pcm, sampleRate, s.rate))
	}
	start := s.consumed.Load()
	pushed := 0
	for i := 0; i < len(samples); i += speakerBlockSize {
		end := min(i+speakerBlockSize, len(samples))
		select {
		case s.next <- samples[i:end]:
			pushed++
		case <-ctx.Done():
			return ctx.Err()
		case <-s.stopCh:
			return errors.New("playback: speaker closed mid-play")
		}
	}
	// Wait until the callback has consumed every pushed chunk, so the tail
	// of this utterance is actually audible before Play returns (the Queue
	// fires OnPlayed and the half-duplex gate resumes only after this).
	// The callback paces at real time, so this blocks about as long as the
	// audio; ctx cancellation and Close still interrupt the wait.
	target := start + int64(pushed)
	for s.consumed.Load() < target {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-s.stopCh:
			return errors.New("playback: speaker closed mid-play")
		case <-time.After(speakerDrainPoll):
		}
	}
	return nil
}

// pcmToInt16 converts little-endian PCM16 bytes to interleaved int16.
func pcmToInt16(pcm []byte) []int16 {
	n := len(pcm) / 2
	out := make([]int16, n)
	for i := range n {
		out[i] = int16(binary.LittleEndian.Uint16(pcm[i*2:]))
	}
	return out
}
