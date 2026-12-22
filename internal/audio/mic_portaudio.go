//go:build portaudio && cgo

// This file is part of package audio; see audio.go for the package doc.
//
// Build guard: this is the ONLY cgo surface of the audio package. It
// compiles only with `-tags portaudio` (and cgo enabled) on a machine
// that has the PortAudio development package — the project's devShell
// provides it. Default builds, tests, and vet (fake-based, no hardware)
// never see this file.
//
// Task 17 runtime finding (the reason this is a CALLBACK stream, not the
// originally specified blocking reads): on this project's dev stack the
// PortAudio default input is the ALSA "default" PCM routed through
// pipewire, and a pending blocking Pa_ReadStream there is NOT unblocked
// by Pa_AbortStream or Pa_StopStream — verified empirically: after Abort
// the read goroutine stayed stuck for 3+ seconds, so Close() joined
// against a live stream and Pa_CloseStream corrupted the heap (SIGABRT
// in the next test). Callback mode was verified to fix exactly this:
// callbacks keep firing at the expected 31.25 ms pace for a 512-frame
// block at 16 kHz, and Abort+Close return in milliseconds. The Python
// oracle also used sounddevice's callback push model, so this moves the
// Go port CLOSER to the oracle.
//
// Structure per Start:
//   - the PortAudio callback (audio thread) stamps a heartbeat, converts
//     the block to PCM16LE (a fresh copy — the binding reuses the buffer)
//     and pushes it onto a small channel, never blocking longer than
//     micCallbackPushTimeout (audio-thread safety: Pa_CloseStream waits
//     for the in-flight callback);
//   - a pump goroutine forwards pushed blocks onto the frames channel
//     (the only closer of frames/done) and signals stream death to
//     RestartableMic the same way a fatal read did in the blocking design;
//   - a watchdog goroutine treats "no callback for micSilenceThreshold"
//     as stream death: in callback mode the binding cannot surface read
//     errors, and callbacks fire continuously while the stream lives
//     (silence included), so silence means the stream died.
package audio

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	pa "github.com/gordonklaus/portaudio"
)

const (
	// micCallbackPushTimeout bounds how long the PortAudio callback
	// (running on the audio thread) may block pushing a converted block.
	// Past the timeout the block is DROPPED: the pump is stalled because
	// the frames consumer is not draining, and the device ring buffer
	// would overflow anyway (the old blocking-read design had the same
	// backpressure property — a stalled consumer stops the audio thread).
	micCallbackPushTimeout = 50 * time.Millisecond

	// micSilenceThreshold is how long the watchdog waits without a single
	// callback before declaring the stream dead. Callbacks fire every
	// ~31 ms while the stream runs (measured: 15 callbacks in 500 ms on
	// the pipewire-routed default input), so 5 s of silence means the
	// stream died, not that the room went quiet.
	micSilenceThreshold = 5 * time.Second

	// micWatchdogTick is the watchdog's polling interval.
	micWatchdogTick = time.Second
)

// paInitOnce initializes PortAudio exactly once per process (the brief:
// "portaudio.Initialize() once"), mirroring the oracle's lazy one-time
// sounddevice backend. Terminate is deliberately never called: the host
// API lives for the process lifetime.
var (
	paInitOnce sync.Once
	paInitErr  error
)

func initPortAudio() error {
	paInitOnce.Do(func() { paInitErr = pa.Initialize() })
	return paInitErr
}

// PortAudioMic is an Input backed by a PortAudio CALLBACK stream: the
// audio thread pushes converted blocks through a pump goroutine onto the
// frames channel. See the file header for why callback mode replaced the
// blocking-read design (Task 17 runtime finding).
type PortAudioMic struct {
	deviceIndex *int // nil → system default input device
	sampleRate  int

	mu       sync.Mutex
	stream   *pa.Stream
	frames   chan Frame
	done     chan struct{}
	stopCh   chan struct{}
	started  bool
	stopping bool

	// lastBeat is the UnixNano time of the most recent callback (the
	// watchdog's liveness signal). The callback → pump handoff channel
	// and the watchdog → pump death signal are per-Start locals passed
	// to the goroutines, never struct fields.
	lastBeat atomic.Int64
}

// NewPortAudioMic creates a microphone input for deviceIndex (nil →
// system default input device) at sampleRate, validated against the
// device list: an out-of-range index is an error, NOT swallowed
// (approved deviation #1; the oracle raised ValueError from start(), the
// Go port surfaces it from the constructor).
func NewPortAudioMic(deviceIndex *int, sampleRate int) (Input, error) {
	if err := initPortAudio(); err != nil {
		return nil, fmt.Errorf("portaudio initialize failed: %w", err)
	}
	if deviceIndex != nil {
		devs, err := pa.Devices()
		if err != nil {
			return nil, fmt.Errorf("portaudio device query failed: %w", err)
		}
		if err := validateDeviceIndex(*deviceIndex, len(devs)); err != nil {
			return nil, err
		}
	}
	return &PortAudioMic{
		deviceIndex: deviceIndex,
		sampleRate:  sampleRate,
		frames:      make(chan Frame, micFrameBuffer),
		stopCh:      make(chan struct{}),
	}, nil
}

// Start opens the stream (512-frame blocks, mono, SIGNED_16 — expressed
// in this binding by a flat []int16 callback buffer, the interleaved
// form; for mono, interleaving is the identity) and launches the pump
// and watchdog goroutines. Errors are returned, never swallowed. Starting
// an already-started mic returns "microphone already started".
func (m *PortAudioMic) Start(ctx context.Context) error {
	m.mu.Lock()
	if m.started {
		m.mu.Unlock()
		return errors.New("microphone already started")
	}

	dev, err := m.inputDevice()
	if err != nil {
		m.mu.Unlock()
		return err
	}

	push := make(chan []byte, 64)
	frames := make(chan Frame, micFrameBuffer)
	done := make(chan struct{})
	stopCh := make(chan struct{})
	deathCh := make(chan struct{}, 1)
	m.lastBeat.Store(time.Now().UnixNano())

	stream, err := pa.OpenStream(pa.StreamParameters{
		Input: pa.StreamDeviceParameters{
			Device:   dev,
			Channels: micChannels,
			Latency:  dev.DefaultHighInputLatency,
		},
		SampleRate:      float64(m.sampleRate),
		FramesPerBuffer: micBlockSize,
	}, func(in []int16) {
		// Audio thread: heartbeat first (the callback may drop the block
		// but the stream is still alive), then a fresh PCM16LE copy
		// (the binding reuses `in` across calls), pushing with a hard
		// timeout so Pa_CloseStream can never wait on a stalled consumer.
		m.lastBeat.Store(time.Now().UnixNano())
		select {
		case push <- int16ToPCM16LE(in):
		case <-stopCh:
		case <-time.After(micCallbackPushTimeout):
		}
	})
	if err != nil {
		m.mu.Unlock()
		return fmt.Errorf("portaudio open stream failed: %w", err)
	}
	if err := stream.Start(); err != nil {
		_ = stream.Close()
		m.mu.Unlock()
		return fmt.Errorf("portaudio start stream failed: %w", err)
	}

	m.frames = frames
	m.done = done
	m.stopCh = stopCh
	m.stream = stream
	m.started = true
	m.stopping = false
	m.mu.Unlock()

	go m.pump(ctx, stream, push, frames, done, stopCh, deathCh)
	go m.watchdog(done, stopCh, deathCh)
	return nil
}

// Frames returns the current frames channel; never nil, even before Start.
func (m *PortAudioMic) Frames() <-chan Frame {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.frames
}

// Close aborts the stream (in callback mode Abort+Close are prompt — the
// in-flight callback times out via stopCh), waits up to micStopJoinTimeout
// for the pump, and closes the stream. Idempotent. Abort errors are
// ignored (the stream is already dead on the fatal path); close errors
// are logged, not returned (Input.Close contract).
func (m *PortAudioMic) Close() error {
	m.mu.Lock()
	if m.stream == nil {
		m.mu.Unlock()
		return nil
	}
	m.stopping = true
	stream := m.stream
	done := m.done
	m.stream = nil
	m.started = false
	close(m.stopCh) // wakes the callback's push select and the pump
	m.mu.Unlock()

	_ = stream.Abort()
	select {
	case <-done:
	case <-time.After(micStopJoinTimeout):
		slog.Warn("microphone pump did not stop within join timeout",
			"device_id", MicDeviceID)
	}
	if err := stream.Close(); err != nil {
		slog.Error("microphone stream close failed", "error", err)
	}
	return nil
}

// inputDevice resolves the capture device: the configured index —
// revalidated here because the device may have gone away since
// construction — or the system default input device. Note pa.Devices()
// caches its list process-wide (the binding's documented behavior).
func (m *PortAudioMic) inputDevice() (*pa.DeviceInfo, error) {
	if m.deviceIndex != nil {
		devs, err := pa.Devices()
		if err != nil {
			return nil, fmt.Errorf("portaudio device query failed: %w", err)
		}
		if err := validateDeviceIndex(*m.deviceIndex, len(devs)); err != nil {
			return nil, err
		}
		dev := devs[*m.deviceIndex]
		if dev.MaxInputChannels < micChannels {
			return nil, fmt.Errorf("device %d has no input channels", *m.deviceIndex)
		}
		return dev, nil
	}
	dev, err := pa.DefaultInputDevice()
	if err != nil {
		return nil, fmt.Errorf("no default input device: %w", err)
	}
	return dev, nil
}

// pump is the ONLY closer of frames/done. It forwards converted blocks
// onto the frames channel, timestamping each frame; it exits (closing
// both channels) on Close (stopCh), context cancellation, or watchdog
// death — the frames close is the Input contract's stream-death signal
// that RestartableMic restarts on. On the death and cancellation paths
// the stream is aborted here so a stuck device stops producing; the
// Pa_CloseStream itself is left to Close (mirroring the blocking design's
// "keeps its stream open after a fatal" contract that RestartableMic's
// closeInner relies on).
func (m *PortAudioMic) pump(ctx context.Context, stream *pa.Stream, push chan []byte, frames chan Frame, done chan struct{}, stopCh chan struct{}, deathCh chan struct{}) {
	defer func() {
		close(frames)
		close(done)
	}()

	sampleRate := m.sampleRate
	for {
		select {
		case pcm := <-push:
			frame := Frame{
				DeviceID:   MicDeviceID,
				Timestamp:  time.Now(),
				PCM16:      pcm,
				SampleRate: sampleRate,
				Channels:   micChannels,
				SourceKind: MicSourceKind,
			}
			select {
			case frames <- frame:
			case <-deathCh:
				slog.Error("microphone stream died; input will restart",
					"device_id", MicDeviceID)
				_ = stream.Abort()
				return
			case <-stopCh:
				return
			case <-ctx.Done():
				_ = stream.Abort()
				return
			}
		case <-deathCh:
			slog.Error("microphone stream died; input will restart",
				"device_id", MicDeviceID)
			_ = stream.Abort()
			return
		case <-stopCh:
			return
		case <-ctx.Done():
			_ = stream.Abort()
			return
		}
	}
}

// watchdog declares the stream dead after micSilenceThreshold without a
// callback (callback mode cannot surface read errors; see the file
// header). It signals the pump once via deathCh and then stands down.
func (m *PortAudioMic) watchdog(done chan struct{}, stopCh chan struct{}, deathCh chan struct{}) {
	ticker := time.NewTicker(micWatchdogTick)
	defer ticker.Stop()
	for {
		select {
		case <-done:
			return
		case <-stopCh:
			return
		case <-ticker.C:
			if time.Since(time.Unix(0, m.lastBeat.Load())) >= micSilenceThreshold {
				select {
				case deathCh <- struct{}{}:
				default: // already signaled
				}
				return
			}
		}
	}
}

// int16ToPCM16LE converts interleaved int16 samples to little-endian
// PCM16 bytes in a freshly allocated slice. PortAudio delivers native-
// endian int16 samples; every target platform for this project is
// little-endian (the PCM16LE invariant). Called on the audio thread —
// the allocation is the copy the Input contract demands (the binding
// reuses its buffer across callbacks).
func int16ToPCM16LE(samples []int16) []byte {
	pcm := make([]byte, len(samples)*2)
	for i, s := range samples {
		u := uint16(s)
		pcm[2*i] = byte(u)
		pcm[2*i+1] = byte(u >> 8)
	}
	return pcm
}
