// This file is part of package ingest; see parse.go for the package doc.
package ingest

import (
	"log/slog"
	"reflect"
	"runtime/debug"
	"slices"
	"sync"
	"time"

	"audioserver/internal/audio"
)

// maxTrackedDevices caps the number of per-device buffers the service keeps
// (LRU: the least-recently-seen device is evicted when the cap is exceeded).
// A hostile or buggy UDP sender rotating source ports would otherwise create
// an unbounded number of "udp:<ip>:<port>" devices and drain memory/CPU. 16
// covers the realistic device fan-out (the oracle's per-peer device model has
// no larger sanctioned use); legitimate clients are unaffected unless they
// exceed the cap.
const maxTrackedDevices = 16

// evictLogInterval throttles the eviction log to at most one line per burst
// (a port-rotating sender evicts on nearly every packet).
const evictLogInterval = time.Second

// Service normalizes incoming packets into audio frames and buffers them
// per device, mirroring the Python oracle's
// services/ingestion.py::AudioIngestionService: one bounded AudioBuffer per
// device_id (capped at maxTrackedDevices, LRU-evicted), normalized frames
// dispatched to registered handlers, and recent-frame access for post-
// wakeword capture.
//
// Handlers are invoked synchronously, in registration order, on whichever
// goroutine delivers packets (Python: "the UDP adapter's receiver thread;
// handlers must not assume a single thread"); handler panics are recovered
// and logged, never propagated. Unlike the oracle (which relied on the GIL),
// Service guards its buffers and handler list with a mutex: Go's receiver
// goroutines and API readers access it concurrently.
type Service struct {
	mu sync.Mutex

	defaultDeviceID string
	sampleRate      int
	channels        int
	// sourceKind is fixed to the oracle's constructor default ("udp");
	// the brief's New signature drops the oracle's source_kind parameter
	// (all oracle callers pass the source per packet anyway).
	sourceKind     string
	maxBufferDepth int

	buffers  map[string]*deviceEntry
	handlers []func(audio.Frame)

	// evictLogAt / evictedSinceLog throttle and summarize the eviction log
	// (see evictIfOverCapLocked). Guarded by mu.
	evictLogAt      time.Time
	evictedSinceLog int
}

// deviceEntry is one tracked device: its bounded buffer plus the last time a
// packet arrived, which drives LRU eviction.
type deviceEntry struct {
	buf      *AudioBuffer
	lastSeen time.Time
}

// New creates an ingestion service, mirroring the oracle's
// AudioIngestionService constructor (device_id, sample_rate, channels,
// max_buffer_depth; source_kind is fixed to "udp" — see the Service
// doc). maxBufferDepth bounds each device's ring buffer (Python default:
// 50).
func New(defaultDeviceID string, sampleRate, channels, maxBufferDepth int) *Service {
	return &Service{
		defaultDeviceID: defaultDeviceID,
		sampleRate:      sampleRate,
		channels:        channels,
		sourceKind:      "udp",
		maxBufferDepth:  maxBufferDepth,
		buffers:         make(map[string]*deviceEntry),
	}
}

// OnFrame registers a frame handler (Python: on_frame). Idempotent — a
// handler already registered is not added twice ("if handler not in
// self._frame_handlers"), deduped by code pointer per the
// events.Bus.Subscribe convention; accepted edge: two distinct closures
// created from the same func literal share a code pointer and are
// therefore treated as the same handler.
func (s *Service) OnFrame(h func(audio.Frame)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, existing := range s.handlers {
		if reflect.ValueOf(existing).Pointer() == reflect.ValueOf(h).Pointer() {
			return
		}
	}
	s.handlers = append(s.handlers, h)
}

// ProcessPacket parses, buffers, and dispatches one datagram (Python:
// process_packet). An empty deviceID resolves to the service's default
// device; an empty source falls back to the service's source kind ("udp")
// — both mirror the oracle's `x or default` falsy fallbacks.
//
// Empty datagrams and datagrams that are nothing but a timestamp prefix
// are dropped silently (oracle: parse returns None). When the per-device
// buffer cannot be created (maxBufferDepth < 1), the failure is logged as
// "ingestion failed" and the packet dropped: the oracle raises
// ValueError("max_packets must be >= 1") out of process_packet, where the
// UDP adapter logs it per packet and ingestion continues; the Go
// ProcessPacket has no error return, so the service absorbs the same
// failure with the same log string.
func (s *Service) ProcessPacket(data []byte, source, deviceID string) {
	resolved := deviceID
	if resolved == "" {
		resolved = s.defaultDeviceID
	}

	payload, ts, ok := ParseAudioPacket(data, time.Now())
	if !ok {
		return
	}

	s.mu.Lock()
	buf, bufErr := s.bufferForLocked(resolved)
	if bufErr == nil {
		buf.Add(payload, ts)
	}
	handlers := slices.Clone(s.handlers)
	s.mu.Unlock()

	if bufErr != nil {
		slog.Error("ingestion failed",
			"device_id", resolved,
			"error", bufErr,
			"stack", string(debug.Stack()))
		return
	}

	kind := source
	if kind == "" {
		kind = s.sourceKind
	}
	frame := audio.Frame{
		DeviceID:   resolved,
		Timestamp:  ts,
		PCM16:      payload,
		SampleRate: s.sampleRate,
		Channels:   s.channels,
		SourceKind: kind,
	}
	for _, h := range handlers {
		func() {
			defer func() {
				if r := recover(); r != nil {
					slog.Error("frame handler failed",
						"device_id", resolved,
						"panic", r,
						"stack", string(debug.Stack()))
				}
			}()
			h(frame)
		}()
	}
}

// GetBufferDepth returns the buffered packet count for a device (Python:
// get_buffer_depth); 0 when the device has never been seen.
func (s *Service) GetBufferDepth(deviceID string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if ent := s.buffers[deviceID]; ent != nil {
		return ent.buf.Len()
	}
	return 0
}

// GetRecentFrames returns up to maxFrames most recent packets for a device
// as normalized audio frames, oldest first (Python: get_recent_frames).
// Unknown device → empty slice.
//
// Oracle quirk mirrored deliberately: reconstructed frames carry the
// SERVICE's source kind ("udp"), not the per-packet source that produced
// them — the oracle's AudioPacket does not retain the source.
func (s *Service) GetRecentFrames(deviceID string, maxFrames int) []audio.Frame {
	s.mu.Lock()
	defer s.mu.Unlock()
	ent := s.buffers[deviceID]
	if ent == nil {
		return []audio.Frame{}
	}
	pkts := ent.buf.recentPackets(maxFrames)
	frames := make([]audio.Frame, 0, len(pkts))
	for _, p := range pkts {
		frames = append(frames, audio.Frame{
			DeviceID:   deviceID,
			Timestamp:  p.ts,
			PCM16:      p.pcm,
			SampleRate: s.sampleRate,
			Channels:   s.channels,
			SourceKind: s.sourceKind,
		})
	}
	return frames
}

// bufferForLocked returns the device's buffer, creating it lazily on first
// sight (Python: _buffer_for). maxBufferDepth < 1 → errMaxPackets (the
// oracle's deferred ValueError). Callers must hold s.mu.
//
// A device's last-seen time is refreshed on every packet (LRU ordering), and
// creating a device beyond maxTrackedDevices first evicts the
// least-recently-seen one, bounding the tracked-device map against
// source-port-rotating senders.
func (s *Service) bufferForLocked(deviceID string) (*AudioBuffer, error) {
	now := time.Now()
	if ent := s.buffers[deviceID]; ent != nil {
		ent.lastSeen = now
		return ent.buf, nil
	}
	if len(s.buffers) >= maxTrackedDevices {
		s.evictIfOverCapLocked(now)
	}
	buf, err := NewAudioBuffer(s.maxBufferDepth)
	if err != nil {
		return nil, err
	}
	s.buffers[deviceID] = &deviceEntry{buf: buf, lastSeen: now}
	return buf, nil
}

// evictIfOverCapLocked deletes the least-recently-seen device so the map
// stays within maxTrackedDevices, and logs the eviction at most once per
// evictLogInterval (summarizing the evictions suppressed since). Callers
// must hold s.mu and have already checked len(s.buffers) >=
// maxTrackedDevices; with a non-empty map this always frees one slot.
func (s *Service) evictIfOverCapLocked(now time.Time) {
	if len(s.buffers) == 0 {
		return // defensive: caller's precondition guarantees one entry
	}
	oldestID := ""
	var oldest time.Time
	for id, ent := range s.buffers {
		if oldestID == "" || ent.lastSeen.Before(oldest) {
			oldestID, oldest = id, ent.lastSeen
		}
	}
	delete(s.buffers, oldestID)
	s.evictedSinceLog++
	if s.evictLogAt.IsZero() || now.Sub(s.evictLogAt) >= evictLogInterval {
		slog.Info("evicted least-recently-seen device from ingest state (device cap reached)",
			"device", oldestID,
			"cap", maxTrackedDevices,
			"evicted_since_last_log", s.evictedSinceLog)
		s.evictLogAt = now
		s.evictedSinceLog = 0
	}
}
