// This file is part of package audio; see audio.go for the package doc.
package audio

import (
	"context"
	"sync"
	"time"
)

// FakeMic is the test double for Input: frames are pushed by tests via
// InjectFrame and failures are simulated via InjectError. Unlike a real
// input it never closes its frames channel — InjectError fails subsequent
// Start calls and drops injected frames; simulating mid-stream death is
// the job of purpose-built stubs (see dyingMic in mic_test.go).
type FakeMic struct {
	frames chan Frame

	mu         sync.Mutex
	started    bool
	stopped    bool
	startCount int
	injectErr  error
}

// NewFakeMic creates a fake microphone whose frames channel is buffered
// 1024, per the Task 5 brief.
func NewFakeMic() *FakeMic {
	return &FakeMic{frames: make(chan Frame, micFrameBuffer)}
}

// Start records the start (Python oracle: is_running = True) and returns
// the injected error, if any — simulating a device that cannot be opened.
func (m *FakeMic) Start(_ context.Context) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.startCount++
	if m.injectErr != nil {
		m.started = false
		return m.injectErr
	}
	m.started = true
	return nil
}

// Frames returns the fake's frames channel; never nil, even before Start.
func (m *FakeMic) Frames() <-chan Frame {
	return m.frames
}

// Close records the stop (Python: is_running = False). Idempotent.
func (m *FakeMic) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.started = false
	m.stopped = true
	return nil
}

// InjectFrame delivers a microphone-normalized frame: device and source
// kind "microphone", 16000 Hz mono, timestamped now. The PCM is copied,
// so the service may retain it while the caller mutates its buffer.
// Frames are dropped once an error has been injected (dead device). The
// send blocks while the 1024-slot channel is full — tests should keep
// draining.
func (m *FakeMic) InjectFrame(pcm []byte) {
	m.mu.Lock()
	if m.injectErr != nil {
		m.mu.Unlock()
		return
	}
	data := make([]byte, len(pcm))
	copy(data, pcm)
	m.mu.Unlock()

	m.frames <- Frame{
		DeviceID:   MicDeviceID,
		Timestamp:  time.Now(),
		PCM16:      data,
		SampleRate: micSampleRate,
		Channels:   micChannels,
		SourceKind: MicSourceKind,
	}
}

// InjectError simulates a device that cannot be opened: subsequent Start
// calls return err verbatim (tests compare with errors.Is / ==) and
// InjectFrame drops frames. The error is surfaced, never swallowed.
func (m *FakeMic) InjectError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.injectErr = err
}

// Started reports whether the fake is currently running (Python:
// is_running).
func (m *FakeMic) Started() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.started
}

// Stopped reports whether Close has been called at least once.
func (m *FakeMic) Stopped() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stopped
}

// StartCount is the number of Start calls so far; RestartableMic tests
// count restarts from it (initial open + restarts).
func (m *FakeMic) StartCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.startCount
}
