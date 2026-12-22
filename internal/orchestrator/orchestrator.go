// Package orchestrator is the integration hub that wires the per-frame
// detection pipeline: device status → wakeword scoring → endpointing machine
// (VAD-gated) → identify → transcribe → event publication.
//
// It mirrors the Python oracle's application/orchestrator.py::Orchestrator
// with one structural upgrade: the oracle's fixed post-trigger capture window
// is replaced by the VAD-gated endpoint.Machine (Task 8), so an utterance
// closes when the speaker actually stops talking instead of after a fixed
// number of bytes.
//
// Concurrency model:
//
//   - OnFrame is the ingestion handler. It never blocks the UDP receiver:
//     each device has its own goroutine fed by a buffered frame channel
//     (depth 1024); overflow drops the frame and bumps a per-device counter
//     (Drops surfaces it), with a rate-limited WARN per device (surfacing,
//     never blocking, never flooding the logs on a saturated channel).
//   - Each device pipeline goroutine owns that device's endpoint.Machine,
//     VAD instance, and rechunking carry-over — no locks, no cross-goroutine
//     machine access (endpoint.Machine is explicitly not concurrency-safe).
//   - One single detection worker goroutine runs identify → transcribe →
//     publish for closed utterances, keeping multi-second STT latency off
//     the ingress path (Python: the 1-thread ThreadPoolExecutor). Detection
//     submits block on a bounded channel; if the worker wedges, backpressure
//     surfaces as frame-channel drops at OnFrame rather than unbounded queueing.
//   - Shutdown drains: frame channels are closed (buffered frames still
//     processed), device goroutines join, the detection channel is closed and
//     the worker joins (draining queued utterances), then per-device VADs
//     are closed.
//
// Collaborator panics never kill the process: frame-path panics are
// recovered and logged (Python parity: the oracle's ingest contained handler
// exceptions), and detection-worker panics surface as detection_error events
// (Python parity: ThreadPoolExecutor captured per-task exceptions).
//
// All collaborators are constructor-injected; tests supply fakes. The real
// wiring (wakeword scorer, silero VAD factory, stt.Service, voiceid.Service)
// is Task 15's job.
package orchestrator

import (
	"context"
	"encoding/binary"
	"fmt"
	"log/slog"
	"math"
	"runtime/debug"
	"sync"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/endpoint"
	"audioserver/internal/events"
	"audioserver/internal/stt"
	"audioserver/internal/vad"
	"audioserver/internal/wakeword"
)

const (
	// frameChannelDepth is the per-device buffered frame channel depth
	// (brief-pinned: 1024).
	frameChannelDepth = 1024

	// detectionQueueDepth bounds the utterances awaiting the single detection
	// worker. The oracle's executor queue was unbounded; this cap converts
	// pathological backlog into frame-channel drops (counted + logged) instead
	// of unbounded memory.
	detectionQueueDepth = 256

	// vadChunkBytes is one VAD chunk: 512 samples × 2 bytes PCM16LE. The
	// endpoint machine consumes exactly this size per Add call. Deliberately
	// separate from the wakeword scorer's 2560-byte windowing.
	vadChunkBytes = 1024

	// maxTrackedDevices is the DEFAULT device-table cap (Config.MaxDevices;
	// 0 resolves here). The UDP path mints one device id per source ip:port
	// (the server wires an empty fixed id), so a sender rotating through
	// ephemeral ports would otherwise grow every per-device resource without
	// bound. Mirrors ingest's buffer-table cap; at the cap a NEW id is
	// admitted only by evicting an IDLE device (see evictIdleLocked) and
	// rejected otherwise — actively streaming devices are never evicted.
	maxTrackedDevices = 16

	// defaultDeviceIdleEvict is the idle age (resolved when
	// Config.DeviceIdleEvict is 0) beyond which a device counts as an
	// eviction victim.
	defaultDeviceIdleEvict = 30 * time.Second
)

// dropWarnInterval is the per-device minimum gap between frame-drop WARN
// logs (the first drop always warns). Deliberately a var so tests shrink
// it to exercise the repeat-warn path without real-time waits.
var dropWarnInterval = 30 * time.Second

// evictLogInterval is the minimum gap between device-table eviction WARN
// logs (the first eviction always warns), mirroring ingest's eviction log:
// a port-rotation storm must not flood the receiver with one line per
// evicted device. Deliberately a var so tests can shrink it.
var evictLogInterval = time.Second

// Config holds the orchestrator's own parameters. WakewordThreshold and
// Cooldown describe the wake-word scorer that Task 15 constructs from the
// same application config; the orchestrator itself consumes only Phrase
// (event fields), Endpoint (the endpointing machine) and SpeakerThreshold
// (the identify threshold override, when > 0).
type Config struct {
	Phrase            string
	WakewordThreshold float64
	Cooldown          time.Duration
	Endpoint          endpoint.Config
	SpeakerThreshold  float64
	// PlaybackGate is the half-duplex gate (speak-back): while Paused
	// reports true for a device, its frames are not processed at all — no
	// device status, no wakeword scoring, no endpointing — and gated frames
	// never count as error drops. Transitions publish playback_paused /
	// playback_resumed exactly once per change. A nil gate (the default)
	// is an absolute no-op. The real wiring is the playback queue's
	// Active() (v1: global).
	PlaybackGate Gate
	// Capture receives every CLOSED utterance (silence/cap closes,
	// including continuations — never cancels: no speech, no exchange)
	// just before the detection worker sees it. The diagnostics audio
	// ring wires it; it runs on the device pipeline goroutine, so it
	// must be bounded and non-blocking (the ring is: clone + append).
	// A nil Capture (the default) is an absolute no-op.
	Capture func(*endpoint.Utterance)
	// MaxDevices caps the device table (pipelines, wake-word scorers, store
	// rows); 0 resolves to maxTrackedDevices. At the cap a NEW id is admitted
	// only by evicting an idle device, and rejected otherwise — actively
	// streaming devices are never evicted (see OnFrame).
	MaxDevices int
	// DeviceIdleEvict is how long a device must go unseen before it counts
	// as idle — the only eviction victim class; 0 resolves to
	// defaultDeviceIdleEvict.
	DeviceIdleEvict time.Duration
}

// Gate is the half-duplex pause seam; the playback package's Queue.Active
// satisfies it structurally via a one-line adapter in the server wiring.
type Gate interface {
	Paused(deviceID string) bool
}

// WakeWordProcessor is the wakeword seam; *wakeword.Scorer satisfies it
// structurally.
type WakeWordProcessor interface {
	Process(pcm []byte, deviceID string) (wakeword.Result, error)
}

// deviceEvictor is the OPTIONAL eviction seam: "this device is gone — release
// its per-device native resources". *wakeword.Scorer satisfies it
// structurally (Evict); a WakeWordProcessor without Evict is tolerated (the
// pipeline and store row are still bounded — only the scorer's own state
// would linger). Called on an evicted pipeline's exit path, never from
// OnFrame.
type deviceEvictor interface {
	Evict(deviceID string) error
}

// VADFactory builds one device's VAD. The real factory wraps the silero
// ONNX session; tests inject synthetic-probability timelines. VADs are
// created lazily at capture start (the device's first wakeword Trigger).
type VADFactory func() (vad.VAD, error)

// Transcriber is the STT seam; *stt.Service satisfies it structurally. In
// fallback mode a failed transcription returns
// ("[transcription unavailable]", nil) — never an error — so the pipeline
// publishes speech_detected with the label instead of a detection_error.
type Transcriber interface {
	Transcribe(pcm []byte) (string, error)
}

// Identifier is the speaker-ID seam; *voiceid.Service satisfies it
// structurally. A nil Identifier (vid == nil at construction) leaves the
// speaker fields null on every event.
type Identifier interface {
	Identify(pcm []byte, threshold *float64) (*string, float64, error)
}

// StreamSession is one utterance's streaming-STT connection (the Wyoming
// seam). Feed streams post-trigger audio while the speaker talks (a stalled
// write blocks at most the session's write deadline, then marks the session
// broken); Finish
// closes the utterance and returns the final transcript, bounded by ctx;
// Cancel abandons the connection without waiting for a transcript. Seg
// returns the session's segment id — the same id its PartialSink partials
// carry — so the published speech_detected can name the utterance's
// segment ("" when the session has none).
// *wyoming.Session satisfies it structurally.
type StreamSession interface {
	Feed(chunk []byte)
	Finish(ctx context.Context) (string, error)
	Cancel()
	Seg() string
}

// StreamFactory creates a streaming session at each utterance's Trigger.
// A nil factory (the default at construction) keeps the orchestrator on
// today's exact behavior: buffer, then HTTP-transcribe at close.
type StreamFactory interface {
	NewStream() (StreamSession, error)
}

// detection is one closed utterance plus the streaming session created at
// its Trigger (nil when streaming is off, the factory failed, or the
// capture fell back to the buffered path). The detection channel carries
// these so the worker can Finish the session that matches the utterance.
type detection struct {
	utterance *endpoint.Utterance
	stream    StreamSession
}

// Orchestrator coordinates ingestion → wakeword → endpointing →
// ID/transcription → events.
type Orchestrator struct {
	cfg        Config
	store      *events.Store
	bus        *events.Bus
	ww         WakeWordProcessor
	vadFactory VADFactory
	tr         Transcriber
	vid        Identifier
	streams    StreamFactory
	depthFn    func(deviceID string) int

	detections chan detection

	mu      sync.Mutex
	closed  bool
	devices map[string]*devicePipeline
	dropped map[string]int64
	// lastDropWarn is the per-device timestamp of the last frame-drop
	// warning (guarded by mu) — the rate limiter for the overflow Warn.
	lastDropWarn map[string]time.Time
	// vadReported is the last "vad" component status pushed to the store
	// (guarded by mu). Transitions are deduplicated so a dying VAD does not
	// churn the store or the logs per chunk — see setVADStatus.
	vadReported string
	// voiceidReported is the last "voiceid" component status pushed to the
	// store (guarded by mu) — the same transition guard as vadReported for
	// the speaker embedder: a broken ONNX runtime must not churn the store
	// per failing utterance — see setVoiceIDStatus.
	voiceidReported string
	// wwFailures / wwLastWarn are the per-device cumulative wakeword
	// failure count and the last failure ERROR's timestamp (guarded by mu)
	// — the rate limiter for the "wakeword processing failed" ERROR, mirroring
	// dropped / lastDropWarn: a persistently failing model factory must not
	// flood the logs per frame.
	wwFailures map[string]int64
	wwLastWarn map[string]time.Time

	// evictTotal counts cumulative device-table evictions; evictLogAt
	// throttles the eviction WARN log (both guarded by mu), mirroring
	// ingest's eviction log: at most one line per evictLogInterval, carrying
	// the cumulative total.
	evictTotal int
	evictLogAt time.Time
	// evacuating marks ids whose deviceGone cleanup is in flight (mu-guarded):
	// the id left the table but its wake-word Evict may still be running
	// OUTSIDE mu, so a re-arrival of the id during the window is dropped
	// rather than racing the cleanup — the reborn guard, serialized without
	// holding mu across Evict.
	evacuating map[string]bool
	// rejectTotal counts cumulative new-id rejections at the cap; rejectLogAt
	// throttles the rejection WARN (both guarded by mu), mirroring
	// evictTotal/evictLogAt.
	rejectTotal int
	rejectLogAt time.Time
	// evacDrops counts frames dropped for ids whose cleanup is in flight;
	// evacLogAt throttles that WARN (both guarded by mu), mirroring
	// rejectTotal/rejectLogAt.
	evacDrops int
	evacLogAt time.Time

	pipelines sync.WaitGroup
	worker    sync.WaitGroup
}

// devicePipeline is one device's frame-processing state. Every field except
// the channel itself is owned by the pipeline goroutine (no concurrent
// access; the machine, VAD and carry-over need no locks) — EXCEPT lastSeen
// and gone, which OnFrame/the evictor touch under mu.
type devicePipeline struct {
	id      string
	frames  chan audio.Frame
	machine *endpoint.Machine
	carry   []byte  // rechunk remainder (< vadChunkBytes), pipeline-goroutine-owned
	v       vad.VAD // nil until lazily created at capture start

	// lastSeen is the device's most recent frame arrival (mu-guarded:
	// written by OnFrame, read by the idle-victim pick at the device cap).
	lastSeen time.Time
	// gone is closed by the idle evictor (under mu) to tell this pipeline's
	// goroutine the device id left the table: stop consuming (buffered frames
	// are stale by definition — the victim was idle, so nothing was waiting on
	// it), run the deviceGone cleanup and exit. Never closed by Shutdown,
	// which instead closes frames and joins via the WaitGroup.
	gone chan struct{}
	// paused is the half-duplex gate state (pipeline-goroutine-owned):
	// playback_paused/playback_resumed publish exactly on transitions.
	paused bool

	// stream is the utterance's streaming-STT session, created at the
	// device's Trigger (or at a cap-close auto-continuation) when a
	// StreamFactory is wired; pipeline-goroutine-owned. A Closed outcome
	// moves it into the detection submission, a re-Trigger cancels it, and
	// pipeline exit (Shutdown with a capture still open) cancels it.
	stream StreamSession
}

// New builds the orchestrator and starts the single detection worker.
// store, bus, ww and tr must be non-nil; vid may be nil (speaker fields
// null); vadFactory may be nil (chunks then carry the NaN VAD-error sentinel
// and captures cancel at max-wait); depthFn may be nil (depth 0); streams
// may be nil — a nil StreamFactory keeps the orchestrator on today's exact
// behavior (buffer, then HTTP-transcribe at close), while a non-nil factory
// streams post-trigger audio to a Wyoming-style session per utterance and
// Finishes it for the transcript at close.
func New(cfg Config, store *events.Store, bus *events.Bus, ww WakeWordProcessor, vadFactory VADFactory, tr Transcriber, vid Identifier, depthFn func(deviceID string) int, streams StreamFactory) *Orchestrator {
	if cfg.MaxDevices <= 0 {
		cfg.MaxDevices = maxTrackedDevices
	}
	if cfg.DeviceIdleEvict <= 0 {
		cfg.DeviceIdleEvict = defaultDeviceIdleEvict
	}
	o := &Orchestrator{
		cfg:          cfg,
		store:        store,
		bus:          bus,
		ww:           ww,
		vadFactory:   vadFactory,
		tr:           tr,
		vid:          vid,
		streams:      streams,
		depthFn:      depthFn,
		detections:   make(chan detection, detectionQueueDepth),
		devices:      make(map[string]*devicePipeline),
		evacuating:   make(map[string]bool),
		dropped:      make(map[string]int64),
		lastDropWarn: make(map[string]time.Time),
		wwFailures:   make(map[string]int64),
		wwLastWarn:   make(map[string]time.Time),
	}
	o.worker.Add(1)
	go o.runWorker()
	return o
}

// OnFrame is the ingestion handler (Python: _on_frame, registered via
// ingestion.on_frame). It never blocks: frames are dispatched to the
// device's goroutine through a non-blocking send; a full channel drops the
// frame and counts it (Drops), warning at most once per device per
// dropWarnInterval with the cumulative count.
func (o *Orchestrator) OnFrame(f audio.Frame) {
	o.mu.Lock()
	if o.closed {
		o.mu.Unlock()
		return
	}
	p := o.devices[f.DeviceID]
	if p == nil {
		// Bounded device table: the UDP path's device id is the source
		// ip:port, so a sender rotating through ephemeral ports keeps minting
		// NEW ids. At the cap, only an IDLE device (unseen beyond
		// cfg.DeviceIdleEvict) is an eviction victim — actively streaming
		// pipelines are never evicted; with none idle, the new id is rejected
		// (rate-limited WARN) instead. A frame for an id whose cleanup is in
		// flight (evacuating) is dropped (counted; rate-limited WARN): the
		// old incarnation is still being released, and admitting the id now
		// would race that cleanup's Evict. OnFrame never JOINS the victim
		// (the receiver must not block) and never closes its frame channel
		// (a send racing the close would panic; OnFrame holds mu across
		// lookup+send, so the stale frames simply go unprocessed — the victim
		// was idle, so by definition nothing was waiting on it).
		if o.evacuating[f.DeviceID] {
			o.evacDropLocked(f.DeviceID, time.Now())
			o.mu.Unlock()
			return
		}
		if len(o.devices) >= o.cfg.MaxDevices && !o.evictIdleLocked(time.Now()) {
			o.rejectLocked(f.DeviceID, time.Now())
			o.mu.Unlock()
			return
		}
		p = &devicePipeline{
			id:       f.DeviceID,
			frames:   make(chan audio.Frame, frameChannelDepth),
			machine:  endpoint.New(o.cfg.Endpoint),
			lastSeen: time.Now(),
			gone:     make(chan struct{}),
		}
		o.devices[f.DeviceID] = p
		o.pipelines.Add(1)
		go p.run(o)
	} else {
		p.lastSeen = time.Now()
	}
	select {
	case p.frames <- f:
		o.mu.Unlock()
	default:
		o.dropped[f.DeviceID]++
		n := o.dropped[f.DeviceID]
		// Surface drops with a rate-limited WARN (first drop, then at most
		// one per device per dropWarnInterval, carrying the cumulative
		// count): a wedged consumer must be visible in the logs, but a
		// saturated channel must not flood them — or the receiver — per
		// dropped frame.
		now := time.Now()
		warn := false
		if last, ok := o.lastDropWarn[f.DeviceID]; !ok || now.Sub(last) >= dropWarnInterval {
			o.lastDropWarn[f.DeviceID] = now
			warn = true
		}
		o.mu.Unlock()
		if warn {
			slog.Warn("frame channel overflow; dropping frames",
				"device", f.DeviceID, "dropped_total", n)
		}
	}
}

// Drops returns how many frames were dropped for deviceID because its frame
// channel was full (surfacing signal for a wedged or overloaded consumer).
func (o *Orchestrator) Drops(deviceID string) int64 {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.dropped[deviceID]
}

// Limits reports the device-table bound the orchestrator resolved: the cap
// on tracked device ids and the idle age beyond which a device counts as an
// eviction victim (diagnostics/tests read the resolved values; Config
// zero-resolves happen once in New).
func (o *Orchestrator) Limits() (maxDevices int, idleEvict time.Duration) {
	return o.cfg.MaxDevices, o.cfg.DeviceIdleEvict
}

// Shutdown stops accepting frames, drains every device pipeline (buffered
// frames are still processed), joins the detection worker (queued
// utterances are still detected and published), and closes all VADs. It is
// idempotent and safe to call concurrently with OnFrame.
//
// Drain note (deliberate): queued detections are Finished
// SERIALLY by the single worker, each a wyoming session bounded only by its
// finish timeout (default-resolved 30s), so a pathological backlog (up to
// detectionQueueDepth items) can make Shutdown long. This mirrors the
// pre-existing HTTP-path drain design — the stream path inherits it, no
// regression — and parallelizing the drain would change the worker's
// serial-identify/transcribe contract, which is out of scope here.
func (o *Orchestrator) Shutdown() {
	o.mu.Lock()
	if o.closed {
		o.mu.Unlock()
		return
	}
	o.closed = true
	for _, p := range o.devices {
		close(p.frames)
	}
	o.mu.Unlock()

	// Drain: `range` over a closed channel consumes the remaining buffered
	// frames first, so pipelines exit only after processing everything queued
	// before Shutdown.
	o.pipelines.Wait()

	// No pipeline can submit anymore → close the detection queue so the
	// worker drains its backlog and joins.
	close(o.detections)
	o.worker.Wait()

	// All goroutines are done; close each device's VAD (native resources).
	for _, p := range o.devices {
		if p.v != nil {
			if err := p.v.Close(); err != nil {
				slog.Error("vad close failed", "device", p.id, "error", err)
			}
		}
	}
}

// run is the per-device goroutine: sequential frame processing, draining any
// frames buffered at Shutdown, or — on idle eviction (gone) — releasing the
// device's resources immediately.
func (p *devicePipeline) run(o *Orchestrator) {
	defer o.pipelines.Done()
	// A session still open when the pipeline exits (capture in progress at
	// Shutdown or eviction) serves no detection: cancel it. Sessions already
	// queued for the worker travel in the detection payload and are Finished
	// there.
	defer func() {
		if p.stream != nil {
			p.stream.Cancel()
			p.stream = nil
		}
	}()
	for {
		// Gone wins over buffered frames: an evicted device's frames are
		// stale (its id left the table as idle), so the exit path skips
		// them. The default check first guarantees a closed gone is never
		// lost to a ready frame in the select below.
		select {
		case <-p.gone:
			o.deviceGone(p)
			return
		default:
		}
		select {
		case f, ok := <-p.frames:
			if !ok {
				// Shutdown closed the channel: drain-then-exit.
				return
			}
			o.processFrame(p, f)
		case <-p.gone:
			o.deviceGone(p)
			return
		}
	}
}

// evictIdleLocked removes the oldest device idle beyond cfg.DeviceIdleEvict
// from the table and signals its pipeline (mu held by OnFrame; the victim
// goroutine does its own cleanup on the exit path — deviceGone — so nothing
// here joins or blocks). Actively streaming devices are never victims; the
// return value reports whether one was found, so a false means the caller
// must reject the new id instead.
func (o *Orchestrator) evictIdleLocked(now time.Time) bool {
	var victim *devicePipeline
	for _, p := range o.devices {
		if now.Sub(p.lastSeen) < o.cfg.DeviceIdleEvict {
			continue
		}
		if victim == nil || p.lastSeen.Before(victim.lastSeen) {
			victim = p
		}
	}
	if victim == nil {
		return false
	}
	delete(o.devices, victim.id)
	close(victim.gone)

	// Rate-limited WARN mirroring ingest's eviction log: a port-rotation
	// storm must not emit one line per evicted device to the receiver.
	o.evictTotal++
	if o.evictLogAt.IsZero() || now.Sub(o.evictLogAt) >= evictLogInterval {
		slog.Warn("device table at cap; evicted idle device",
			"device", victim.id, "cap", o.cfg.MaxDevices, "evicted_total", o.evictTotal)
		o.evictLogAt = now
	}
	return true
}

// rejectLocked counts a new-id rejection at the cap and rate-limits its WARN
// (mu held by OnFrame): a port-rotation storm must not flood the receiver
// with one line per rejected frame.
func (o *Orchestrator) rejectLocked(deviceID string, now time.Time) {
	o.rejectTotal++
	if o.rejectLogAt.IsZero() || now.Sub(o.rejectLogAt) >= evictLogInterval {
		slog.Warn("device table at cap; no idle device to evict; rejecting new id",
			"device", deviceID, "cap", o.cfg.MaxDevices, "rejected_total", o.rejectTotal)
		o.rejectLogAt = now
	}
}

// evacDropLocked counts a frame dropped for an id whose cleanup is in
// flight and rate-limits its WARN (mu held by OnFrame): the drop must
// surface, but a port-rotation storm re-feeding the id must not flood the
// receiver with one line per dropped frame.
func (o *Orchestrator) evacDropLocked(deviceID string, now time.Time) {
	o.evacDrops++
	if o.evacLogAt.IsZero() || now.Sub(o.evacLogAt) >= evictLogInterval {
		slog.Warn("frames for a device mid-evacuation; dropping",
			"device", deviceID, "evac_drops", o.evacDrops)
		o.evacLogAt = now
	}
}

// deviceGone is the evicted pipeline's exit path: release the device id's
// resources — VAD session, wake-word scorer (via the deviceEvictor seam),
// store row and per-device counters — then exit. It runs on the pipeline
// goroutine after any frame already read from the channel was processed, so
// a stale in-flight frame can never re-add a store row after this eviction
// (processFrame's UpdateDeviceStatus precedes it).
//
// The id-keyed cleanup is guarded against a REBORN id: an evicted device can
// be re-fed before this goroutine runs its exit path, and a late
// Evict/EvictDevice would wipe the new incarnation's store row and wake-word
// scorer. The guard is the evacuating claim, taken under mu and RELEASED
// before the blocking wake-word Evict: while the id is marked, OnFrame drops
// the id's frames, so no new pipeline can appear for it and the late Evict
// cannot race a reborn insert — the reborn serialization survives without
// holding mu across Evict (which waits on the scorer's lock, held by Process
// across a lazy model load; holding mu then would stall every OnFrame — the
// UDP receiver and the mic pump — for the load's duration). The VAD close
// stays unconditional and first: p.v belongs to this goroutine alone.
//
// The microphone's store row is exempt from EvictDevice: it is user-facing
// device state (its ingress status belongs to the device list), so an evicted
// mic releases its scorer and counters but never its row.
func (o *Orchestrator) deviceGone(p *devicePipeline) {
	if p.v != nil {
		if err := p.v.Close(); err != nil {
			slog.Error("vad close failed", "device", p.id, "error", err)
		}
		p.v = nil
	}

	o.mu.Lock()
	if _, reborn := o.devices[p.id]; reborn {
		// A NEW pipeline owns the id now (it was re-fed before this cleanup
		// ran): its incarnation keeps the row, the scorer and the counters.
		o.mu.Unlock()
		return
	}
	o.evacuating[p.id] = true
	delete(o.dropped, p.id)
	delete(o.lastDropWarn, p.id)
	delete(o.wwFailures, p.id)
	delete(o.wwLastWarn, p.id)
	o.mu.Unlock()

	if ev, ok := o.ww.(deviceEvictor); ok {
		if err := ev.Evict(p.id); err != nil {
			slog.Error("wake-word evict failed", "device", p.id, "error", err)
		}
	}
	if p.id != audio.MicDeviceID {
		o.store.EvictDevice(p.id)
	}

	o.mu.Lock()
	delete(o.evacuating, p.id)
	o.mu.Unlock()
}

// processFrame is one frame's pipeline, in Python _on_frame order: device
// status → wakeword → scoreboard → endpoint Add → Trigger + publish.
func (o *Orchestrator) processFrame(p *devicePipeline, f audio.Frame) {
	// Python parity: the oracle's ingest contained handler exceptions; a
	// panic here drops only this frame (logged), never the process.
	defer func() {
		if r := recover(); r != nil {
			slog.Error("frame processing failed",
				"device", f.DeviceID, "panic", r, "stack", string(debug.Stack()))
		}
	}()

	// 0) Half-duplex gate: while playback is active for this device, the
	// frame is not processed at all (no self-echo scoring, no endpointing)
	// and never counts as an error drop. Transitions publish exactly once;
	// p.paused is pipeline-goroutine-owned.
	if o.cfg.PlaybackGate != nil {
		if paused := o.cfg.PlaybackGate.Paused(f.DeviceID); paused != p.paused {
			p.paused = paused
			evtType := "playback_resumed"
			if paused {
				evtType = "playback_paused"
			}
			o.publish(events.Event{
				EventType: evtType,
				Timestamp: f.Timestamp,
				DeviceID:  f.DeviceID,
			})
		}
		if p.paused {
			return
		}
	}

	// 1) Device ingress state (Python: update_device_status; ingress_ok
	// defaults True in the oracle's DeviceStatus — frames arriving means
	// ingestion works).
	depth := 0
	if o.depthFn != nil {
		depth = o.depthFn(f.DeviceID)
	}
	o.store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:           f.DeviceID,
		SourceKind:         f.SourceKind,
		LastSeen:           f.Timestamp,
		AudioLevelDBFS:     rmsDBFS(f.PCM16),
		IngressOK:          true,
		BufferDepthPackets: depth,
	})

	// 2) Wakeword scoring. Error → component status + log; the frame is
	// skipped (no score, no endpointing), matching the oracle's propagation
	// out of _on_frame.
	res, err := o.ww.Process(f.PCM16, f.DeviceID)
	if err != nil {
		o.store.SetComponentStatus("wakeword", "error")
		// Rate-limit the ERROR like the drop WARN (first failure, then at
		// most one per device per dropWarnInterval) and carry the
		// cumulative failure count (mirroring dropped_total): a
		// persistently failing model factory (~12-33 frames/sec/device —
		// the realistic trigger is running from the wrong CWD) must not
		// flood the logs per frame.
		o.mu.Lock()
		o.wwFailures[f.DeviceID]++
		n := o.wwFailures[f.DeviceID]
		now := time.Now()
		warn := false
		if last, ok := o.wwLastWarn[f.DeviceID]; !ok || now.Sub(last) >= dropWarnInterval {
			o.wwLastWarn[f.DeviceID] = now
			warn = true
		}
		o.mu.Unlock()
		if warn {
			slog.Error("wakeword processing failed", "device", f.DeviceID,
				"failed_total", n, "error", err)
		}
		return
	}

	// 3) Scoreboard (Python: update_wakeword_score with the configured
	// phrase, not the scorer's own Phrase field).
	o.store.UpdateWakewordScore(o.cfg.Phrase, res.Score)

	// 4) Endpointing: rechunk the frame into whole 1024-byte VAD chunks with
	// carry-over, and feed the machine. Pre-trigger chunks carry the NaN
	// sentinel (the machine ignores probability while idle and rotates the
	// pre-roll ring); from capture start on, each chunk gets a real
	// probability. Every frame's chunks share the frame's timestamp — the
	// machine's timing is frame-granular, which is well below the
	// silence-threshold resolution that matters.
	for _, chunk := range p.rechunk(f.PCM16) {
		prob := float32(math.NaN())
		vadLost := false
		if p.v != nil {
			pr, verr := p.v.Process(int16Chunk(chunk))
			if verr != nil {
				// Surface the failure (spec anti-goal: never log-only):
				// transition-guarded store write + ONE log per state
				// change. The lost VAD also ENDS THE SPEECH: the
				// in-flight capture closes HERE as end-of-speech
				// instead of riding the NaN sentinel to the
				// cap — where a run latched before the loss would
				// auto-continue every cap close with no way to observe
				// the speaker's silence. A VAD that errors once will
				// likely error again, so the capture must not depend on
				// the VAD coming back; the broken VAD is dropped and the
				// next Trigger re-creates the session (ensureVAD) — the
				// re-create attempt lives at that existing lazy seam, not
				// here: an immediately re-created session would score no
				// frames while the device is idle, on a runtime that just
				// failed.
				if o.setVADStatus("error") {
					slog.Error("vad processing failed", "device", f.DeviceID, "error", verr)
				}
				dropVAD(p)
				vadLost = true
			} else {
				prob = pr
				// A successful Process after errors flips the component
				// back to ok (no-op while the state already says ok).
				o.setVADStatus("ok")
			}
		}
		// Streaming: feed every post-trigger chunk to the open session BEFORE
		// the machine sees it, so a closing utterance's session carries
		// exactly its PostAudio (the trigger frame's own chunks rotated the
		// pre-roll ring and were never streamed).
		if p.stream != nil {
			p.stream.Feed(chunk)
		}
		var outcome endpoint.Outcome
		if vadLost {
			// The error chunk is buffered into the closing utterance (the
			// machine appends it), which finalizes as an end-of-speech
			// close; an idle device just rotates the pre-roll ring.
			outcome = p.machine.CloseCapture(f.DeviceID, chunk, f.Timestamp)
		} else {
			outcome = p.machine.Add(f.DeviceID, chunk, f.Timestamp, prob)
		}
		if outcome.Closed != nil {
			// The diagnostics ring taps the CLOSED utterance here — before
			// the detection worker consumes it — so the bundle can pair the
			// audio with the speech_detected transcript later. Cancels never
			// reach this branch.
			if o.cfg.Capture != nil {
				o.cfg.Capture(outcome.Closed)
			}
			// Single detection worker owns everything downstream. The send
			// blocks only if the worker's backlog is full — under that
			// backpressure the frame channel fills and OnFrame drops (counted
			// + logged) instead of the receiver stalling.
			o.detections <- detection{utterance: outcome.Closed, stream: p.stream}
			p.stream = nil
			if outcome.Continued {
				// Cap close with a sustained speech run: the machine already
				// re-armed internally and is capturing the follow-on segment,
				// so open a fresh streaming session through the SAME factory
				// path the Trigger block uses — the continuation must stream
				// live partials, not silently fall back to buffered. A factory
				// error keeps the existing buffered behavior. Deliberately NOT
				// calling p.v.Reset() (the Trigger block's capture-start reset):
				// the run carries over, and resetting mid-speech would bias the
				// continuation's first probabilities — and no wakeword was
				// spoken, so no wakeword_detected is published.
				if o.streams != nil {
					sess, err := o.streams.NewStream()
					if err != nil {
						slog.Warn("streaming session creation failed; using buffered transcription",
							"device", f.DeviceID, "error", err)
					} else {
						p.stream = sess
					}
				}
			}
		} else if outcome.Cancelled {
			// The capture was cancelled (max-wait / cancel path): the open
			// session's audio matches no utterance — abandon it.
			if p.stream != nil {
				p.stream.Cancel()
				p.stream = nil
			}
		} else if outcome.Provisional || outcome.Resumed {
			// Speculative soft close / speech resume: surface the machine's
			// outcome on the bus so consumers pair it with the segment
			// (the streamer dispatches / cancels its speculative [FINAL]).
			// Published from the pipeline goroutine; bus handlers must not
			// block (the streamer's enqueue is select/default non-blocking).
			o.publishSpeculative(f, p, outcome)
		}
	}

	// 5) Trigger: freeze the pre-roll (which now includes this frame's
	// chunks — Python parity: add_audio_frame runs before
	// on_wakeword_detected), create the VAD lazily at capture start, and
	// publish wakeword_detected with the FRAME timestamp.
	if res.Triggered {
		// Trigger+session conflict: a Trigger arriving while a session is
		// OPEN means the machine restarts the capture and discards the
		// previous post buffer — the session's audio matches no utterance.
		// Cancel it and run the restarted capture on the buffered path.
		// (A Close in step 4 already moved any open session into the
		// detection submission and cleared p.stream, so the two never fight
		// over one session.)
		if p.stream != nil {
			p.stream.Cancel()
			p.stream = nil
		} else if o.streams != nil {
			sess, err := o.streams.NewStream()
			if err != nil {
				slog.Warn("streaming session creation failed; using buffered transcription",
					"device", f.DeviceID, "error", err)
			} else {
				p.stream = sess
			}
		}
		p.machine.Trigger(f.DeviceID, res.Score, f.Timestamp)
		o.ensureVAD(p)
		if p.v != nil {
			// New capture: clear the detector's hidden state so the tail of
			// utterance N-1 (or hours of idle) cannot bias the first
			// probabilities of utterance N. Runs HERE — at capture start on
			// the pipeline goroutine that owns p.v — never per frame (a
			// mid-utterance Reset would change detection semantics). A
			// freshly created VAD starts zeroed, so the Reset is a harmless
			// no-op on the first capture.
			p.v.Reset()
		}
		phrase := o.cfg.Phrase
		o.publish(events.Event{
			EventType:      "wakeword_detected",
			Timestamp:      f.Timestamp,
			DeviceID:       f.DeviceID,
			WakewordPhrase: &phrase,
			WakewordScores: []float64{res.Score},
		})
	}
}

// ensureVAD creates the device's VAD on capture start (lazy: silent devices
// never pay the ONNX session cost). A factory error is logged AND surfaced
// in the component status — captures then cancel at max-wait instead of
// crashing, but /api/health shows vad=error instead of a silent ok.
func (o *Orchestrator) ensureVAD(p *devicePipeline) {
	if p.v != nil || o.vadFactory == nil {
		return
	}
	v, err := o.vadFactory()
	if err != nil {
		slog.Error("vad creation failed", "device", p.id, "error", err)
		o.setVADStatus("error")
		return
	}
	p.v = v
	o.setVADStatus("ok")
}

// setVADStatus records the vad component status in the store, but only
// when it differs from the last reported value: a dying VAD failing on
// every chunk must not churn the store or the logs per frame (the
// transition-only rate limit; callers log alongside a true transition).
// Returns whether the status actually changed. Safe for concurrent
// pipeline goroutines.
func (o *Orchestrator) setVADStatus(value string) bool {
	o.mu.Lock()
	changed := o.vadReported != value
	if changed {
		o.vadReported = value
	}
	o.mu.Unlock()
	if changed {
		o.store.SetComponentStatus("vad", value)
	}
	return changed
}

// setVoiceIDStatus records the voiceid component status in the store, but
// only when it differs from the last reported value — the same
// transition-only guard as setVADStatus: an embedder failing on every
// utterance must not churn the store per detection_error. The per-error
// logging stays with failDetection (the detection_error event carries the
// cause). Returns whether the status actually changed.
func (o *Orchestrator) setVoiceIDStatus(value string) bool {
	o.mu.Lock()
	changed := o.voiceidReported != value
	if changed {
		o.voiceidReported = value
	}
	o.mu.Unlock()
	if changed {
		o.store.SetComponentStatus("voiceid", value)
	}
	return changed
}

// dropVAD closes and unlinks the device's VAD after a Process failure so
// the next Trigger re-creates the session (ensureVAD retries when p.v is
// nil). p.v is pipeline-goroutine-owned; this runs on that goroutine.
func dropVAD(p *devicePipeline) {
	if p.v == nil {
		return
	}
	v := p.v
	p.v = nil
	if err := v.Close(); err != nil {
		slog.Error("vad close after failure", "device", p.id, "error", err)
	}
}

// rechunk splits pcm into whole vadChunkBytes pieces, prepending and
// consuming the carried-over remainder from previous frames. The carry is
// owned by the pipeline goroutine and accessed only here.
func (p *devicePipeline) rechunk(pcm []byte) [][]byte {
	data := pcm
	if len(p.carry) > 0 {
		data = make([]byte, 0, len(p.carry)+len(pcm))
		data = append(data, p.carry...)
		data = append(data, pcm...)
		p.carry = nil
	}
	n := len(data) / vadChunkBytes
	out := make([][]byte, 0, n)
	for i := 0; i < n; i++ {
		out = append(out, data[i*vadChunkBytes:(i+1)*vadChunkBytes])
	}
	if rest := len(data) - n*vadChunkBytes; rest > 0 {
		p.carry = append([]byte(nil), data[n*vadChunkBytes:]...)
	}
	return out
}

// int16Chunk converts one 1024-byte PCM16LE chunk to the 512 int16 samples
// the VAD contract requires (little-endian).
func int16Chunk(b []byte) []int16 {
	out := make([]int16, len(b)/2)
	for i := range out {
		out[i] = int16(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return out
}

// runWorker is the single detection worker (Python: the 1-thread
// ThreadPoolExecutor): it processes closed utterances serially and joins
// when the detection channel is closed and drained.
func (o *Orchestrator) runWorker() {
	defer o.worker.Done()
	for d := range o.detections {
		o.processDetection(d)
	}
}

// processDetection runs identify (when wired) then transcribe, then
// publishes speech_detected. Any failure follows the pinned contract: a
// detection_error event plus store.AddError with
// "detection processing failed for {device_id}: {exc}".
// The three STT paths the badge names (Event.Metadata["stt_path"]),
// documented at the seam where every path is decided (transcribe and the
// failDetection call sites below):
//
//   - "wyoming":  the stream session's Finish returned the transcript —
//     streaming STT produced the text.
//   - "fallback": a stream session existed but its Finish failed; the
//     buffered HTTP transcription produced the text (the existing
//     slog.Warn marks the same moment in the logs).
//   - "buffered": no stream session was involved at all (streaming off,
//     factory error, or the session was cancelled at a retrigger).
//
// On detection_error the badge names the LAST ATTEMPTED path: "wyoming"
// when a stream session had been created, else "buffered".
const (
	sttPathWyoming  = "wyoming"
	sttPathFallback = "fallback"
	sttPathBuffered = "buffered"
)

func (o *Orchestrator) processDetection(d detection) {
	u := d.utterance
	// Python parity: executor tasks captured exceptions instead of killing
	// the pool; a collaborator panic becomes a detection error, not a crash.
	// The attached stream is cancelled here too: nothing will Finish it, and
	// leaving it open would leak the TCP connection until the server closes
	// it (Cancel is idempotent and a no-op after Finish already ran).
	defer func() {
		if r := recover(); r != nil {
			slog.Error("detection worker recovered", "device", u.DeviceID, "panic", r)
			if d.stream != nil {
				d.stream.Cancel()
			}
			o.failDetection(u, fmt.Errorf("panic: %v", r), attemptedPath(d))
		}
	}()

	var speakerID *string
	var confidence *float64
	if o.vid != nil {
		var thr *float64
		if o.cfg.SpeakerThreshold > 0 {
			t := o.cfg.SpeakerThreshold
			thr = &t
		}
		id, conf, err := o.vid.Identify(u.PostAudio, thr)
		if err != nil {
			// Spec anti-goal (the same mandate that added "vad" to
			// healthComponents): an embedder failure — a missing
			// libonnxruntime, a corrupted resemblyzer.onnx — must surface
			// in /api/health, not only in the per-utterance
			// detection_error logs. Transition-guarded store write; the
			// failDetection below keeps the per-error log.
			o.setVoiceIDStatus("error")
			if d.stream != nil {
				d.stream.Cancel() // no detection will consume this session
			}
			o.failDetection(u, err, attemptedPath(d))
			return
		}
		// A successful Identify flips the component back to ok (no-op
		// while the state already says ok).
		o.setVoiceIDStatus("ok")
		speakerID = id
		confidence = &conf
	}

	transcript, path, err := o.transcribe(d)
	if err != nil {
		// Strict-mode unreachable/failed request. (Fallback mode never
		// errors: it returns the pinned label with a nil error, which is
		// published as a normal speech_detected below.)
		o.failDetection(u, err, path)
		return
	}

	// The pinned fallback label substituted for a real transcript: publish
	// a dedicated stt_fallback event so the degradation is visible to the
	// operator (the 2026-12-16 17:20Z incident read the silent placeholder
	// as a TTS outage). One check covers BOTH substitution paths
	// (buffered-only and stream-fail→buffered) because both converge here
	// with transcript == label. Published BEFORE the speech_detected below
	// so the event order reads causally; the placeholder itself is
	// untouched and still rides the speech_detected event.
	if transcript == stt.FallbackTranscript {
		fallbackMeta := map[string]any{
			"stt_path":     path,
			"triggered_at": events.FormatISO(u.TriggeredAt),
		}
		if d.stream != nil {
			// Same segment identity as the speech_detected close below.
			if seg := d.stream.Seg(); seg != "" {
				fallbackMeta["seg"] = seg
			}
		}
		o.publish(events.Event{
			EventType:     "stt_fallback",
			Timestamp:     time.Now(),
			DeviceID:      u.DeviceID,
			Transcription: &transcript,
			Metadata:      fallbackMeta,
		})
	}

	phrase := o.cfg.Phrase
	metadata := map[string]any{
		"pre_audio_bytes":  len(u.PreAudio),
		"post_audio_bytes": len(u.PostAudio),
		"triggered_at":     events.FormatISO(u.TriggeredAt),
		"stt_path":         path,
	}
	if d.stream != nil {
		// The utterance's wyoming segment id: consumers that track
		// per-segment state (the streamer's sealed exchanges) pair this
		// close with THEIR segment by identity, never by arrival order.
		if seg := d.stream.Seg(); seg != "" {
			metadata["seg"] = seg
		}
	}
	o.publish(events.Event{
		EventType:         "speech_detected",
		Timestamp:         time.Now(),
		DeviceID:          u.DeviceID,
		WakewordPhrase:    &phrase,
		WakewordScores:    []float64{u.WakewordScore},
		SpeakerID:         speakerID,
		SpeakerConfidence: confidence,
		Transcription:     &transcript,
		Metadata:          metadata,
	})
}

// transcribe produces the utterance's transcript and the STT path the
// badge names: the attached stream session's Finish when one is present
// (its text replaces the HTTP path — never double-transcribing), else the
// buffered HTTP call. A stream failure warns and falls back to
// o.tr.Transcribe(u.PostAudio); the fallback's existing mode semantics
// (fallback label / strict error) apply unchanged. The session bounds its
// own wait (the wyoming factory carries the configured timeout), so the
// worker blocks at most that long.
func (o *Orchestrator) transcribe(d detection) (string, string, error) {
	if d.stream == nil {
		text, err := o.tr.Transcribe(d.utterance.PostAudio)
		if err != nil {
			return "", sttPathBuffered, err
		}
		return text, sttPathBuffered, nil
	}
	text, err := d.stream.Finish(context.Background())
	if err == nil {
		return text, sttPathWyoming, nil
	}
	slog.Warn("stream transcription failed; falling back to buffered transcription",
		"device", d.utterance.DeviceID, "error", err)
	// The HTTP attempt that follows IS the fallback path — whether it
	// succeeds (transcript + "fallback") or fails (error + "fallback",
	// the last path attempted).
	text, err = o.tr.Transcribe(d.utterance.PostAudio)
	if err != nil {
		return "", sttPathFallback, err
	}
	return text, sttPathFallback, nil
}

// attemptedPath names the STT path a pre-transcription failure should
// carry: before transcribe runs, the last attempted path is simply
// whether a stream session had been created.
func attemptedPath(d detection) string {
	if d.stream != nil {
		return sttPathWyoming
	}
	return sttPathBuffered
}

// failDetection records and publishes a detection failure with the exact
// pinned error string (Python: add_error(f"detection processing failed for
// {device}: {exc}") + the detection_error event). sttPath names the last
// attempted STT path in the event metadata (the TUI badge).
func (o *Orchestrator) failDetection(u *endpoint.Utterance, cause error, sttPath string) {
	o.store.AddError(fmt.Sprintf("detection processing failed for %s: %s", u.DeviceID, cause))
	slog.Error("detection processing failed", "device", u.DeviceID, "error", cause)
	msg := cause.Error()
	o.publish(events.Event{
		EventType: "detection_error",
		Timestamp: time.Now(),
		DeviceID:  u.DeviceID,
		Error:     &msg,
		Metadata:  map[string]any{"stt_path": sttPath},
	})
}

// publish records in the snapshot history AND broadcasts (Python: _publish).
func (o *Orchestrator) publish(e events.Event) {
	o.store.AddEvent(e)
	o.bus.Publish(e)
}

// publishSpeculative publishes the machine's Provisional (speech_soft_closed)
// or Resumed (speech_resumed) outcome. The streaming session's segment id
// rides in Metadata["seg"] when one is attached, so per-segment consumers
// pair the event by identity; the buffered path publishes without it.
func (o *Orchestrator) publishSpeculative(f audio.Frame, p *devicePipeline, outcome endpoint.Outcome) {
	et := "speech_resumed"
	if outcome.Provisional {
		et = "speech_soft_closed"
	}
	e := events.Event{
		EventType: et,
		Timestamp: f.Timestamp,
		DeviceID:  f.DeviceID,
	}
	if p.stream != nil {
		if seg := p.stream.Seg(); seg != "" {
			e.Metadata = map[string]any{"seg": seg}
		}
	}
	o.publish(e)
}

// rmsDBFS computes the frame's audio level in dBFS (approved deviation #2):
// RMS of the int16-LE samples, rendered as 20*log10(rms/32768). It returns
// nil for an empty payload or digital silence — rms 0 would render -Inf,
// and a non-finite float64 breaks json.Marshal on /api/devices.
func rmsDBFS(pcm []byte) *float64 {
	if len(pcm) == 0 {
		return nil
	}
	n := len(pcm) / 2
	if n == 0 {
		return nil
	}
	var sumSq float64
	for i := range n {
		s := float64(int16(binary.LittleEndian.Uint16(pcm[2*i:])))
		sumSq += s * s
	}
	rms := math.Sqrt(sumSq / float64(n))
	if rms == 0 {
		return nil
	}
	level := 20 * math.Log10(rms/32768)
	return &level
}
