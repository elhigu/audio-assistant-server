// Package wakeword provides wake-word detection for the audio server.
//
// The Scorer is a parity port of the Python oracle
// (src/audio_server/services/wakeword.py) layered over openwakeword 0.4.0:
// arbitrary-length PCM16LE bytes are buffered per device and scored in the
// 80 ms (1280-sample, 2560-byte) windows openwakeword requires. Each window
// runs the mel frontend + scorer networks ported in features.go, mirroring
// openwakeword's Model/AudioFeatures streaming state machine.
//
// Per-device state (byte buffers, ONNX sessions, frontend buffers,
// prediction history) is created lazily on the device's first scored window,
// mirroring the oracle's per-device openwakeword Model instances — the model
// is stateful across predict calls, so two devices must never share one.
//
// Trigger semantics (oracle parity): Triggered = score >= threshold AND the
// device's cooldown has elapsed; a trigger stamps the cooldown clock; Reset
// clears buffers, scores and prediction history but deliberately keeps the
// cooldown timing.
package wakeword

import (
	"encoding/binary"
	"fmt"
	"sync"
	"time"
)

const (
	// windowSamples is the openwakeword inference window: 1280 samples =
	// 80 ms at 16 kHz (oracle: services/wakeword.py CHUNK_SAMPLES).
	windowSamples = 1280

	// windowBytes is one scoring window in PCM16LE bytes.
	windowBytes = windowSamples * 2

	// predictionWarmupFrames is the oracle Model's initialization window:
	// openwakeword zeros every prediction until the device's prediction
	// buffer holds 5 frames (model.py: `if len(self.prediction_buffer[cls])
	// < 5: predictions[cls] = 0.0`).
	predictionWarmupFrames = 5
)

// Result is the outcome of one Process call: the configured wake phrase, the
// device's latest full-window score (0.0 until the first window completes),
// and whether this call triggered the wakeword.
type Result struct {
	Phrase    string
	Score     float64
	Triggered bool
}

// deviceScorer is the per-device ML seam: it scores exactly one
// 1280-sample window and carries that device's frontend/prediction state.
// The ONNX implementation lives in features.go; unit tests inject fakes.
type deviceScorer interface {
	// Score consumes one 80 ms window of PCM16 samples and returns the
	// wake-word prediction for that window (a probability in [0, 1] once
	// past the warmup zeroing).
	Score(window []int16) (float64, error)

	// ResetPredictionBuffer clears the openwakeword prediction-buffer state
	// (re-arming the warmup zeroing) while keeping the feature frontend,
	// mirroring the oracle's Model.reset().
	ResetPredictionBuffer()
}

// scorerFactory builds one device's scorer, mirroring the oracle's
// _ensure_model(device_id) (per-device openwakeword Model instances). The
// real factory (newONNXFactory) loads the ONNX models lazily on the
// device's first scored chunk.
type scorerFactory func(deviceID string) (deviceScorer, error)

// deviceState is one device's buffered input, latest score and scorer.
type deviceState struct {
	buffer []byte
	score  float64
	scorer deviceScorer
}

// Scorer buffers audio per device and scores complete 80 ms windows. It is
// safe for concurrent use: one mutex guards all per-device state, so the UDP
// receiver and the microphone callback may feed distinct (or the same)
// device ids concurrently, exactly like the oracle service's single lock.
type Scorer struct {
	mu sync.Mutex

	phrase    string
	threshold float64
	cooldown  time.Duration
	clock     func() time.Time

	factory scorerFactory

	devices     map[string]*deviceState
	lastTrigger map[string]time.Time

	closed bool
}

// New creates a Scorer that scores windows with the openwakeword models
// staged next to modelPath (see newONNXFactory / features.go). Validation
// mirrors the oracle's WakewordConfig: threshold must be in (0, 1] and
// cooldownSeconds must be >= 0. The model is NOT touched here — it loads
// lazily per device on the first scored chunk, and a missing model file
// surfaces as an error from Process (the caller maps that to component
// status in T15). A nil clock defaults to time.Now.
func New(modelPath, phrase string, threshold, cooldownSeconds float64, clock func() time.Time) (*Scorer, error) {
	return newScorer(phrase, threshold, cooldownSeconds, clock, newONNXFactory(modelPath))
}

// newScorer is the shared constructor; tests inject a fake scorerFactory.
func newScorer(phrase string, threshold, cooldownSeconds float64, clock func() time.Time, factory scorerFactory) (*Scorer, error) {
	if !(threshold > 0 && threshold <= 1) {
		return nil, fmt.Errorf("wakeword: threshold must be in (0, 1], got %v", threshold)
	}
	if cooldownSeconds < 0 {
		return nil, fmt.Errorf("wakeword: cooldown_seconds must be >= 0, got %v", cooldownSeconds)
	}
	if clock == nil {
		clock = time.Now
	}
	return &Scorer{
		phrase:      phrase,
		threshold:   threshold,
		cooldown:    time.Duration(cooldownSeconds * float64(time.Second)),
		clock:       clock,
		factory:     factory,
		devices:     make(map[string]*deviceState),
		lastTrigger: make(map[string]time.Time),
	}, nil
}

// Process buffers pcm for deviceID and scores every complete 2560-byte
// (80 ms) window it accumulates, retaining any sub-chunk remainder. The
// returned Score is the device's latest window score (the max prediction of
// that window; 0.0 when no window has completed yet) and Triggered reports
// whether any window scored >= threshold with the device's cooldown elapsed.
// The first scored chunk loads the device's model lazily; load or scoring
// failures are returned as errors.
func (s *Scorer) Process(pcm []byte, deviceID string) (Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return Result{}, fmt.Errorf("wakeword: Process called after Close")
	}

	dev := s.devices[deviceID]
	if dev == nil {
		dev = &deviceState{}
		s.devices[deviceID] = dev
	}
	dev.buffer = append(dev.buffer, pcm...)

	triggered := false
	for len(dev.buffer) >= windowBytes {
		// Decode the window BEFORE the in-place retention below: the
		// retention shifts the remainder over the front of the same
		// backing array the window aliases, so decoding afterwards would
		// read corrupted bytes.
		samples := make([]int16, windowSamples)
		for i := range samples {
			samples[i] = int16(binary.LittleEndian.Uint16(dev.buffer[i*2 : i*2+2]))
		}

		// Retain the remainder in place (oracle: del buffer[:CHUNK_BYTES]).
		dev.buffer = append(dev.buffer[:0], dev.buffer[windowBytes:]...)

		if dev.scorer == nil {
			sc, err := s.factory(deviceID)
			if err != nil {
				return Result{}, fmt.Errorf("wakeword: loading model for device %q: %w", deviceID, err)
			}
			dev.scorer = sc
		}

		score, err := dev.scorer.Score(samples)
		if err != nil {
			return Result{}, fmt.Errorf("wakeword: scoring device %q: %w", deviceID, err)
		}
		dev.score = score
		if score >= s.threshold && s.cooldownElapsed(deviceID) {
			triggered = true
			s.lastTrigger[deviceID] = s.clock()
		}
	}
	return Result{Phrase: s.phrase, Score: dev.score, Triggered: triggered}, nil
}

// cooldownElapsed mirrors the oracle: no trigger yet means elapsed; otherwise
// the measured gap must be >= the configured cooldown.
func (s *Scorer) cooldownElapsed(deviceID string) bool {
	last, ok := s.lastTrigger[deviceID]
	if !ok {
		return true
	}
	return s.clock().Sub(last) >= s.cooldown
}

// Reset clears deviceID's byte buffer and latest score and re-arms the
// prediction warmup, mirroring the oracle's reset(): the cooldown timing is
// deliberately kept (the cooldown guards against re-firing on real-world
// audio, not against resets). The feature-frontend state also persists,
// exactly like the oracle's Model.reset() (which only clears the
// prediction buffer). Unknown devices are a no-op.
func (s *Scorer) Reset(deviceID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	dev, ok := s.devices[deviceID]
	if !ok {
		return
	}
	dev.buffer = dev.buffer[:0]
	dev.score = 0
	if dev.scorer != nil {
		dev.scorer.ResetPredictionBuffer()
	}
}

// Evict releases one device's state entirely — the ONNX scorer, buffered
// audio, latest score and cooldown timing — as if the device had never been
// seen; a later Process for that id rebuilds the scorer lazily and may
// trigger immediately. Unknown devices are a no-op. This is the eviction
// seam for the orchestrator's bounded device table: the UDP path mints one
// device id per source ip:port, so ids that stopped sending must not keep
// five ONNX sessions (and their buffers) alive forever. A Close error from
// the device scorer is returned but does NOT keep the state around — the
// entry is dropped either way.
func (s *Scorer) Evict(deviceID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	dev, ok := s.devices[deviceID]
	if !ok {
		return nil
	}
	var err error
	if c, ok := dev.scorer.(interface{ Close() error }); ok {
		err = c.Close()
	}
	delete(s.devices, deviceID)
	delete(s.lastTrigger, deviceID)
	return err
}

// CurrentScore returns the device's latest full-window score, or 0.0 for a
// device that has never completed a window (oracle: scores.get(id, 0.0)).
func (s *Scorer) CurrentScore(deviceID string) float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if dev, ok := s.devices[deviceID]; ok {
		return dev.score
	}
	return 0.0
}

// Close releases the native ONNX resources of every loaded device scorer.
// The Scorer must not be used afterwards; the shared onnxruntime
// environment is process-global and intentionally left alive.
func (s *Scorer) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true

	var firstErr error
	note := func(err error) {
		if err != nil && firstErr == nil {
			firstErr = err
		}
	}
	for _, dev := range s.devices {
		if c, ok := dev.scorer.(interface{ Close() error }); ok {
			note(c.Close())
			dev.scorer = nil
		}
	}
	return firstErr
}
