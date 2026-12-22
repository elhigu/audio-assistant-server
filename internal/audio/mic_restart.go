// This file is part of package audio; see audio.go for the package doc.
package audio

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"time"
)

// Restart policy — approved deviation #1: on stream failure the mic is
// retried up to maxMicRestarts times with micBackoffs delays (1s/2s/4s);
// once exhausted, onGiveUp fires so the server can record
// DeviceStatus{device_id:"microphone", ingress_ok:false} + ERROR log
// (wired in Task 15). The Python oracle instead swallowed mic failures
// (log, is_running=False, no retry, no device status); here the failure
// SURFACES while the server keeps running.
const (
	maxMicRestarts = 3

	// micStopJoinTimeout bounds how long Close waits for the supervisor
	// goroutine to exit (mirrors the oracle's thread.join(timeout=2.0) and
	// ingest.UDPServer's stopJoinTimeout).
	micStopJoinTimeout = 2 * time.Second

	// micHealthyIntervalDefault is the sustained-streaming threshold for
	// restart-budget reset (final-review I1): an attempt that ran at least
	// this long before failing resets the restart counter, so give-up fires
	// only on repeatedly-early failures — not on occasional long-lived
	// deaths (e.g. pipewire suspending a live stream, surfaced by the 5s
	// callback-silence watchdog in mic_portaudio.go).
	micHealthyIntervalDefault = 10 * time.Minute
)

// micBackoffs are the delays before restart attempts 1..3.
var micBackoffs = []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}

// RestartableMic wraps an Input with the bounded restart policy and hands
// consumers a stable frames channel: whatever the inner mic does across
// restarts, frames are forwarded here and the channel is never closed
// (consumers stop via context cancellation, as with every input in this
// project). The wrapper itself never crashes the process: a permanently
// dead mic exhausts the policy, fires onGiveUp once, and stays dead until
// Close.
type RestartableMic struct {
	inner    Input
	onGiveUp func()
	sleep    func(time.Duration)

	// healthyInterval is the sustained-streaming threshold that resets the
	// restart counter (see micHealthyIntervalDefault).
	healthyInterval time.Duration

	mu       sync.Mutex
	frames   chan Frame
	stopCh   chan struct{}
	done     chan struct{}
	stopping bool
	running  bool
}

// NewRestartableMic creates the wrapper. A nil onGiveUp is allowed (no
// status seam wired); a nil sleep defaults to time.Sleep — tests inject a
// recording hook so the 1s/2s/4s backoff costs no real time. The restart
// budget resets after any attempt that streamed for at least
// micHealthyIntervalDefault (10 minutes).
func NewRestartableMic(inner Input, onGiveUp func(), sleep func(time.Duration)) *RestartableMic {
	return NewRestartableMicWithHealthyInterval(inner, onGiveUp, sleep, micHealthyIntervalDefault)
}

// NewRestartableMicWithHealthyInterval is NewRestartableMic with an explicit
// sustained-healthy-streaming threshold; tests inject a short interval so
// the reset is observable in milliseconds. A non-positive interval falls
// back to the production default.
func NewRestartableMicWithHealthyInterval(inner Input, onGiveUp func(), sleep func(time.Duration), healthyInterval time.Duration) *RestartableMic {
	if sleep == nil {
		sleep = time.Sleep
	}
	if healthyInterval <= 0 {
		healthyInterval = micHealthyIntervalDefault
	}
	return &RestartableMic{
		inner:           inner,
		onGiveUp:        onGiveUp,
		sleep:           sleep,
		healthyInterval: healthyInterval,
		frames:          make(chan Frame, micFrameBuffer),
		stopCh:          make(chan struct{}),
	}
}

// Frames returns the wrapper's stable buffered channel — non-nil before
// Start, and unchanged across inner restarts.
func (m *RestartableMic) Frames() <-chan Frame {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.frames
}

// Start launches the supervisor goroutine and returns immediately: a dead
// or missing device never blocks or crashes the caller (the server keeps
// running; failures surface through onGiveUp and the logs). Starting an
// already-running wrapper returns "microphone already started".
func (m *RestartableMic) Start(ctx context.Context) error {
	m.mu.Lock()
	if m.running {
		m.mu.Unlock()
		return errors.New("microphone already started")
	}
	m.frames = make(chan Frame, micFrameBuffer)
	m.stopCh = make(chan struct{})
	m.done = make(chan struct{})
	m.stopping = false
	m.running = true
	m.mu.Unlock()

	go m.supervise(ctx)
	return nil
}

// Close stops the supervisor and the inner mic, waiting up to
// micStopJoinTimeout for the supervisor to exit. Idempotent. Errors are
// logged inside the implementations, never returned (see Input.Close).
func (m *RestartableMic) Close() error {
	m.mu.Lock()
	if m.stopping || !m.running {
		m.stopping = true
		m.mu.Unlock()
		return nil
	}
	m.stopping = true
	close(m.stopCh)
	done := m.done
	m.mu.Unlock()

	select {
	case <-done:
	case <-time.After(micStopJoinTimeout):
		slog.Warn("microphone supervisor did not stop within join timeout",
			"device_id", MicDeviceID)
	}
	return nil
}

// supervise runs the restart policy: each attempt either ends cleanly
// (Close / context cancellation) or fails; failures are released, logged,
// and retried with backoff until the budget is exhausted, then onGiveUp
// fires exactly once.
func (m *RestartableMic) supervise(ctx context.Context) {
	defer func() {
		m.mu.Lock()
		m.running = false
		m.mu.Unlock()
		close(m.done)
	}()

	restarts := 0
	for {
		if m.isStopping() || ctx.Err() != nil {
			return
		}

		attemptStarted := time.Now()
		err := m.attempt(ctx)
		if err == nil {
			return // clean shutdown
		}
		if m.isStopping() || ctx.Err() != nil {
			m.closeInner()
			return
		}

		// Release the failed attempt's resources before retrying or giving
		// up (a PortAudioMic keeps its stream open after a fatal read).
		m.closeInner()

		slog.Error("microphone stream failed",
			"device_id", MicDeviceID,
			"error", err,
			"restart_attempt", restarts+1,
			"max_restarts", maxMicRestarts)

		// Final-review I1: an attempt that streamed for at least the healthy
		// interval earned a fresh budget — the 3-restart cap exists for
		// rapidly-repeated early failures, not for occasional long-lived
		// deaths (pipewire suspend cycles). Checked before the give-up
		// test so a healthy-then-dying mic never exhausts.
		if streamed := time.Since(attemptStarted); streamed >= m.healthyInterval {
			slog.Info("microphone restart budget reset after sustained healthy streaming",
				"device_id", MicDeviceID,
				"streamed_for", streamed.Truncate(time.Second))
			restarts = 0
		}

		if restarts >= maxMicRestarts {
			slog.Error("microphone restart attempts exhausted; ingress unavailable",
				"device_id", MicDeviceID,
				"attempts", restarts+1,
				"last_error", err)
			if m.onGiveUp != nil {
				m.onGiveUp()
			}
			return
		}

		m.sleepBackoff(micBackoffs[restarts])
		restarts++
	}
}

// attempt runs one capture attempt, forwarding frames to the wrapper's
// channel. It returns nil on clean shutdown (Close / ctx cancellation) and
// an error on fatal stream failure: Start failing, or the inner frames
// channel closing while running (the Input contract's stream-death signal).
func (m *RestartableMic) attempt(ctx context.Context) error {
	if err := m.inner.Start(ctx); err != nil {
		return fmt.Errorf("microphone start failed: %w", err)
	}

	m.mu.Lock()
	frames := m.inner.Frames()
	out := m.frames
	stopCh := m.stopCh
	m.mu.Unlock()

	for {
		select {
		case f, ok := <-frames:
			if !ok {
				return errors.New("microphone stream closed unexpectedly")
			}
			select {
			case out <- f:
			case <-ctx.Done():
				m.closeInner()
				return nil
			case <-stopCh:
				m.closeInner()
				return nil
			}
		case <-ctx.Done():
			m.closeInner()
			return nil
		case <-stopCh:
			m.closeInner()
			return nil
		}
	}
}

// sleepBackoff waits d, but returns early when Close fires. The injected
// sleep still receives the full duration (tests record it verbatim); an
// abandoned sleep goroutine is harmless.
func (m *RestartableMic) sleepBackoff(d time.Duration) {
	done := make(chan struct{})
	go func() {
		m.sleep(d)
		close(done)
	}()

	m.mu.Lock()
	stopCh := m.stopCh
	m.mu.Unlock()

	select {
	case <-done:
	case <-stopCh:
	}
}

func (m *RestartableMic) isStopping() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stopping
}

// closeInner releases the inner mic's resources, logging (not returning)
// close errors per the Input.Close contract.
func (m *RestartableMic) closeInner() {
	if err := m.inner.Close(); err != nil {
		slog.Debug("microphone inner close failed", "error", err)
	}
}
