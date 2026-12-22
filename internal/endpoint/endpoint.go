// Package endpoint implements the VAD-gated endpointing state machine that
// decides when a triggered speaker has actually stopped talking.
//
// This machine REPLACES the Python oracle's defective fixed-window capture
// (src/audio_server/services/post_wakeword_capture.py), which froze a
// 32000-byte pre-roll and then truncated the post-trigger window to 96000
// bytes (~3 s at 16 kHz PCM16LE mono) — cutting long utterances off
// mid-word. The state machine here instead:
//
//   - rotates a per-device pre-roll ring while idle, keeping the newest
//     PreRollSeconds*SampleRate*2 bytes;
//   - on wakeword Trigger, freezes that ring as the utterance's PreAudio and
//     starts capture: EVERY post-trigger chunk accumulates into PostAudio,
//     including pre-speech-start audio (parity with the oracle's post-window
//     semantics — the window is just no longer truncated);
//   - runs VAD timing per 512-sample chunk: speech is
//     `speechProb >= VadThreshold`; a continuous speech run >= MinSpeechMS
//     latches speechStarted; afterwards a continuous silence run >=
//     SilenceThresholdSeconds closes the utterance (FinalizedBy "silence")
//     with the complete post-trigger audio;
//   - cancels (no decode, zero bytes to STT) when no speech ever started and
//     the capture age reaches MaxWaitForSpeechSeconds;
//   - force-closes at MaxUtteranceSeconds of post-trigger audio
//     (FinalizedBy "cap");
//   - when that cap force-close lands while a sustained speech run is
//     active, re-arms the capture internally instead of returning to idle
//     (Outcome.Continued): the monologue's remainder accumulates as a
//     follow-on segment with no gap and no overlap — the new segment's
//     PreAudio is nil, its TriggeredAt is the closing chunk's ts, and the
//     wakeword score carries over. Silence and cancel closes never
//     continue. MaxAutoContinuations bounds the re-arms per wakeword
//     Trigger chain (0 = unlimited). A Trigger during a continuation
//     restarts capture as usual; since continuation freezes no pre-roll,
//     the restarted utterance's PreAudio is nil.
//   - treats speechProb = NaN (the VAD-error sentinel) as "buffer the audio,
//     skip the timing update": run-length counters are neither advanced nor
//     reset by error chunks, but the cap still bounds such a capture;
//   - ends the speech on a LOST VAD (CloseCapture): the orchestrator's VAD
//     dying mid-capture finalizes the capture as an end-of-speech ("silence")
//     close with the audio buffered so far, instead of riding the NaN
//     sentinel to the cap — where a run latched before the loss would
//     auto-continue every cap close with no way to observe the speaker's
//     silence;
//   - restarts accumulation on a second Trigger during capture (clears the
//     post buffer, updates TriggeredAt/Score, KEEPS the frozen pre-roll —
//     Python parity);
//   - fully isolates devices, and after Close/Cancel frames flow back to
//     pre-roll rotation.
//
// Pure logic: no I/O, no ONNX, no wall clock of its own — every timing
// decision uses the ts supplied by the caller. Machine is NOT safe for
// concurrent use; the orchestrator (Task 12) feeds it from a single
// goroutine. Callers map config keys into Config (passed by value).
package endpoint

import (
	"math"
	"time"
)

// FinalizedBy values carried by a closed Utterance.
const (
	FinalizedBySilence = "silence" // trailing silence >= SilenceThresholdSeconds
	FinalizedByCap     = "cap"     // post-trigger audio >= MaxUtteranceSeconds
)

const bytesPerSample = 2 // PCM16LE

// Config holds the endpointing parameters. The orchestrator maps config keys
// onto these; the machine takes the struct by value and never mutates it.
type Config struct {
	PreRollSeconds          float64 // pre-roll ring size in seconds (1.0 → 32000 B @ 16 kHz)
	MinSpeechMS             int     // continuous speech run required to latch speechStarted
	SilenceThresholdSeconds float64 // trailing silence run that closes the utterance
	MaxUtteranceSeconds     float64 // hard cap on post-trigger audio (force-close "cap")
	MaxWaitForSpeechSeconds float64 // capture age without speechStarted → cancel
	VadThreshold            float32 // speechProb >= threshold counts as speech
	SampleRate              int     // Hz (16000)

	// MaxAutoContinuations bounds how many times one wakeword Trigger chain
	// may auto-continue a cap-closed utterance while the speaker is still
	// talking (runaway guard). 0 means unlimited. Every wakeword Trigger
	// resets the per-chain counter.
	MaxAutoContinuations int

	// SpeculativeCloseSeconds soft-closes the utterance EARLY once the
	// trailing silence run reaches this duration (Outcome.Provisional),
	// without resetting the silence run: the authoritative silence close
	// still lands on the full SilenceThresholdSeconds timeline. 0 disables.
	SpeculativeCloseSeconds float64
}

// Utterance is a finalized capture handed to downstream processing (STT).
type Utterance struct {
	DeviceID      string
	TriggeredAt   time.Time
	WakewordScore float64
	PreAudio      []byte // frozen pre-roll ring snapshot at Trigger time
	PostAudio     []byte // ALL post-trigger bytes, including the closing chunk
	FinalizedBy   string // "silence" | "cap"
}

// Outcome is what one Add() call reports. The zero value means "nothing
// happened"; at most one of Closed/Cancelled is ever set per call.
type Outcome struct {
	Closed    *Utterance
	Cancelled bool

	// Continued is true only when Closed is a cap close that RE-ARMED the
	// capture in the same Add call (a sustained speech run was active at
	// the closing chunk and the per-chain continuation limit was not
	// spent): the speaker is still talking and the next chunk starts the
	// follow-on segment. Silence closes and cancels never set it.
	Continued bool

	// Provisional is true on the chunk where the trailing silence run first
	// reaches Config.SpeculativeCloseSeconds (at most once per capture, only
	// when speechStarted is latched): the utterance may be soft-closed
	// downstream NOW, but the silence clock is NOT reset — the
	// authoritative close still lands SilenceThresholdSeconds after the
	// silence run started. Never set together with Closed/Cancelled.
	Provisional bool

	// Resumed is true on the chunk where a speech run sustained for at
	// least MinSpeechMS follows a Provisional in the same capture: the
	// soft close must be cancelled downstream. Never set together with
	// Closed/Cancelled.
	Resumed bool
}

// Machine is the endpointing state machine: one deviceState per device id,
// each with its own pre-roll ring and capture state.
type Machine struct {
	cfg              Config
	ringCap          int // PreRollSeconds × SampleRate × 2 bytes
	minSpeech        time.Duration
	silenceThreshold time.Duration
	speculativeClose time.Duration
	maxWait          time.Duration
	capBytes         int // MaxUtteranceSeconds × SampleRate × 2 bytes
	devices          map[string]*deviceState
}

// deviceState is the per-device endpointing state. While capturing, the ring
// is untouched (frames accumulate into post); while idle, frames rotate
// through the ring.
type deviceState struct {
	ring *ring

	capturing bool
	triggerAt time.Time
	score     float64
	frozenPre []byte // pre-roll snapshot taken at Trigger (nil when idle)
	post      []byte // post-trigger accumulation (nil when idle)

	speechStarted   bool      // latched once a speech run >= MinSpeechMS
	speechRunStart  time.Time // zero when no active speech run
	silenceRunStart time.Time // zero when no active silence run

	// speculativeDone latches Outcome.Provisional for the current capture
	// (one per capture; cleared by Trigger, resetToIdle and cap-close
	// continuation re-arm); resumeCandidateStart debounces the speech run
	// that follows a provisional (>= MinSpeechMS sustained → Outcome.Resumed,
	// candidate cleared on fire and by any silence chunk).
	speculativeDone      bool
	resumeCandidateStart time.Time

	// continuations counts the cap-close auto-continuations spent in the
	// current wakeword Trigger chain (runaway guard vs
	// Config.MaxAutoContinuations); every Trigger resets it to 0.
	continuations int
}

// New builds a Machine for the given config.
func New(cfg Config) *Machine {
	m := &Machine{
		cfg:              cfg,
		ringCap:          int(cfg.PreRollSeconds * float64(cfg.SampleRate) * bytesPerSample),
		minSpeech:        time.Duration(cfg.MinSpeechMS) * time.Millisecond,
		silenceThreshold: time.Duration(cfg.SilenceThresholdSeconds * float64(time.Second)),
		speculativeClose: time.Duration(cfg.SpeculativeCloseSeconds * float64(time.Second)),
		maxWait:          time.Duration(cfg.MaxWaitForSpeechSeconds * float64(time.Second)),
		capBytes:         int(cfg.MaxUtteranceSeconds * float64(cfg.SampleRate) * bytesPerSample),
		devices:          make(map[string]*deviceState),
	}
	if m.ringCap < 0 {
		m.ringCap = 0
	}
	if m.capBytes < 0 {
		m.capBytes = 0
	}
	return m
}

func (m *Machine) device(deviceID string) *deviceState {
	d := m.devices[deviceID]
	if d == nil {
		d = &deviceState{ring: newRing(m.ringCap)}
		m.devices[deviceID] = d
	}
	return d
}

// Trigger records a wakeword hit for deviceID at ts.
//
// Idle device: the current pre-roll ring is frozen as PreAudio and capture
// begins. Device already capturing (second Trigger): accumulation restarts —
// the post buffer is cleared and TriggeredAt/Score updated — but the frozen
// pre-roll snapshot is KEPT (Python parity). Trigger never returns an
// Outcome; closes and cancels only surface from Add.
func (m *Machine) Trigger(deviceID string, score float64, ts time.Time) {
	d := m.device(deviceID)
	if !d.capturing {
		d.frozenPre = d.ring.snapshot()
	}
	d.capturing = true
	d.triggerAt = ts
	d.score = score
	d.post = nil
	d.speechStarted = false
	d.speechRunStart = time.Time{}
	d.silenceRunStart = time.Time{}
	d.speculativeDone = false // fresh capture: may go provisional again
	d.resumeCandidateStart = time.Time{}
	d.continuations = 0 // new Trigger chain: the continuation budget resets
}

// Add consumes one 512-sample chunk (1024 bytes of PCM16LE @ 16 kHz) for
// deviceID at ts with the chunk's VAD speech probability.
//
// Idle device: pcm rotates the pre-roll ring; the returned Outcome is zero.
// Capturing device: pcm is appended to the post-trigger buffer FIRST, then
// VAD timing updates the run-length counters, then the close/cancel checks
// run in order: silence close, cap force-close, no-speech cancel.
//
// speechProb = NaN (VAD-error sentinel): the audio is still buffered but the
// timing update is skipped entirely — run-length counters are neither
// advanced nor reset — while the cap check still applies.
func (m *Machine) Add(deviceID string, pcm []byte, ts time.Time, speechProb float32) Outcome {
	d := m.device(deviceID)
	if !d.capturing {
		d.ring.write(pcm)
		return Outcome{}
	}

	// Post-trigger audio accumulates unconditionally, including the chunk
	// that closes the utterance and pre-speech-start audio.
	d.post = append(d.post, pcm...)

	if !math.IsNaN(float64(speechProb)) {
		if speechProb >= m.cfg.VadThreshold {
			// Speech: end any silence run, extend (or start) the speech run.
			d.silenceRunStart = time.Time{}
			if d.speechRunStart.IsZero() {
				d.speechRunStart = ts
				if d.speculativeDone {
					// New speech run after a soft close: start the resume
					// debounce candidate (R4: sub-MinSpeechMS blips extend
					// the capture without cancelling the speculative run).
					d.resumeCandidateStart = ts
				}
			}
			if !d.speechStarted && ts.Sub(d.speechRunStart) >= m.minSpeech {
				d.speechStarted = true
			}
			if d.speculativeDone && !d.resumeCandidateStart.IsZero() &&
				ts.Sub(d.resumeCandidateStart) >= m.minSpeech {
				// Sustained resume: the soft close is stale downstream.
				d.resumeCandidateStart = time.Time{}
				return Outcome{Resumed: true}
			}
		} else {
			// Silence: end any speech run, extend (or start) the silence run.
			d.speechRunStart = time.Time{}
			d.resumeCandidateStart = time.Time{}
			if d.silenceRunStart.IsZero() {
				d.silenceRunStart = ts
			}
			if d.speechStarted && ts.Sub(d.silenceRunStart) >= m.silenceThreshold {
				return m.closeUtterance(deviceID, d, FinalizedBySilence, ts)
			}
			if m.speculativeClose > 0 && !d.speculativeDone && d.speechStarted &&
				ts.Sub(d.silenceRunStart) >= m.speculativeClose {
				// Soft close: the silence clock keeps running untouched, so
				// the authoritative close still lands on the full
				// SilenceThresholdSeconds timeline.
				d.speculativeDone = true
				return Outcome{Provisional: true}
			}
		}
	}
	// NaN probabilities skip the timing update above but never the cap.

	if m.capBytes > 0 && len(d.post) >= m.capBytes {
		return m.closeUtterance(deviceID, d, FinalizedByCap, ts)
	}
	if !d.speechStarted && !ts.Before(d.triggerAt.Add(m.maxWait)) {
		return m.cancelCapture(d)
	}
	return Outcome{}
}

// CloseCapture appends pcm to deviceID's in-flight capture and finalizes it
// as an end-of-speech ("silence") close: the caller's VAD is LOST (Process
// errored) and can no longer gate endpointing, so the capture ends HERE with
// the audio buffered so far instead of riding the NaN sentinel to the cap —
// where a speech run latched before the loss would auto-continue every cap
// close (canContinue keys on the un-reset run state) and a silent room would
// stream cap-length audio to STT forever. A silence close never continues.
// When the device is idle the chunk simply rotates the pre-roll ring
// (exactly as Add does) and the outcome is empty.
func (m *Machine) CloseCapture(deviceID string, pcm []byte, ts time.Time) Outcome {
	d := m.device(deviceID)
	if !d.capturing {
		d.ring.write(pcm)
		return Outcome{}
	}
	if !d.speechStarted {
		// No speech ever latched: there is no utterance to end — cancel
		// like the maxWait no-speech path does, instead of finalizing a
		// pre-roll-only capture through STT.
		return m.cancelCapture(d)
	}
	d.post = append(d.post, pcm...)
	return m.closeUtterance(deviceID, d, FinalizedBySilence, ts)
}

// closeUtterance finalizes the capture as an Utterance. A cap close with
// an active sustained speech run at the closing chunk RE-ARMS the capture
// in the same call instead of returning to idle (Outcome.Continued): the
// speaker is still talking, so the monologue continues as a follow-on
// segment without a new wakeword. ts (the closing chunk's timestamp)
// becomes the continuation's triggerAt. Silence closes and cancels always
// return the device to idle (frames resume rotating through the
// pre-roll ring).
func (m *Machine) closeUtterance(deviceID string, d *deviceState, finalizedBy string, ts time.Time) Outcome {
	u := &Utterance{
		DeviceID:      deviceID,
		TriggeredAt:   d.triggerAt,
		WakewordScore: d.score,
		PreAudio:      d.frozenPre,
		PostAudio:     d.post,
		FinalizedBy:   finalizedBy,
	}
	if finalizedBy == FinalizedByCap && m.canContinue(d) {
		// Re-arm for the continuation segment. The Utterance above holds
		// the closing segment's buffers; re-arming nils d.post/frozenPre
		// without touching them.
		d.continuations++
		d.triggerAt = ts  // the closing chunk's ts starts segment 2
		d.frozenPre = nil // mid-utterance: NO pre-roll (a pre-roll would DUPLICATE boundary words across the two transcripts)
		d.post = nil      // segment 2 accumulates from the NEXT chunk: zero gap, zero overlap
		d.silenceRunStart = time.Time{}
		d.speculativeDone = false // segment 2 may go provisional on its own
		d.resumeCandidateStart = time.Time{}
		// Carried over deliberately: score, speechStarted (the run is
		// ongoing) and speechRunStart (kept — the run never ended).
		return Outcome{Closed: u, Continued: true}
	}
	m.resetToIdle(d)
	return Outcome{Closed: u}
}

// canContinue reports whether a cap close may auto-continue: a sustained
// speech run must be active at the closing chunk (a single-chunk flap or a
// silence run never continues), and the per-Trigger-chain continuation
// budget (Config.MaxAutoContinuations, 0 = unlimited) must not be spent.
//
// NaN closing chunks key on the STATE, not the chunk: NaN skips the timing
// update entirely, so a run latched by real speech before the VAD broke is
// still "active" (speechRunStart un-reset) and continues — while an
// all-NaN capture never latched a run and never continues.
func (m *Machine) canContinue(d *deviceState) bool {
	if !d.speechStarted || d.speechRunStart.IsZero() {
		return false
	}
	if m.cfg.MaxAutoContinuations > 0 && d.continuations >= m.cfg.MaxAutoContinuations {
		return false
	}
	return true
}

// cancelCapture discards the capture (no decode, zero bytes to STT) and
// returns the device to idle.
func (m *Machine) cancelCapture(d *deviceState) Outcome {
	m.resetToIdle(d)
	return Outcome{Cancelled: true}
}

func (m *Machine) resetToIdle(d *deviceState) {
	d.capturing = false
	d.frozenPre = nil
	d.post = nil
	d.speechStarted = false
	d.speechRunStart = time.Time{}
	d.silenceRunStart = time.Time{}
	d.speculativeDone = false
	d.resumeCandidateStart = time.Time{}
}

// ring is a fixed-capacity byte ring retaining the newest `size` bytes
// written to it. Writes larger than the capacity keep their trailing `size`
// bytes. snapshot returns the held bytes oldest-first as a fresh copy, so
// callers can freeze it without aliasing ring.buf.
type ring struct {
	buf  []byte
	size int
	n    int // bytes currently held (<= size)
	pos  int // next write position
}

func newRing(size int) *ring {
	if size < 0 {
		size = 0
	}
	return &ring{buf: make([]byte, size), size: size}
}

func (r *ring) write(p []byte) {
	if r.size == 0 || len(p) == 0 {
		return
	}
	if len(p) >= r.size {
		p = p[len(p)-r.size:]
		copy(r.buf, p)
		r.pos = 0
		r.n = r.size
		return
	}
	first := r.size - r.pos
	if first > len(p) {
		first = len(p)
	}
	copy(r.buf[r.pos:], p[:first])
	if rest := len(p) - first; rest > 0 {
		copy(r.buf, p[first:])
	}
	r.pos += len(p)
	if r.pos >= r.size {
		r.pos -= r.size
	}
	r.n += len(p)
	if r.n > r.size {
		r.n = r.size
	}
}

// snapshot returns the held bytes oldest-first as a fresh copy.
func (r *ring) snapshot() []byte {
	out := make([]byte, r.n)
	if r.n == 0 {
		return out
	}
	start := r.pos - r.n
	if start < 0 {
		start += r.size
	}
	first := copy(out, r.buf[start:])
	copy(out[first:], r.buf)
	return out
}
