package events

import (
	"maps"
	"slices"
	"sync"
	"time"
)

// DeviceStatus is the ingress state of one audio input device, mirroring
// the Python oracle's domain/models.py::DeviceStatus (last_seen_ts →
// LastSeen; last_audio_level_dbfs → AudioLevelDBFS, nil when no audio has
// been measured yet).
type DeviceStatus struct {
	DeviceID           string
	SourceKind         string
	LastSeen           time.Time
	AudioLevelDBFS     *float64
	IngressOK          bool
	BufferDepthPackets int
}

// Store is the mutex-protected in-memory snapshot store, mirroring
// application/state_store.py::SnapshotStore: device statuses, bounded
// recent-event and recent-error histories, the pinned latest detection,
// wakeword scores, and component statuses.
//
// Every getter returns copies (fresh slices/maps), so mutating returned
// values cannot corrupt the store. Element-level sharing mirrors the
// Python oracle's shallow list()/dict() copies: e.g. an Event's Metadata
// map is shared between the stored and returned copies.
type Store struct {
	mu sync.Mutex

	// StartedAt is when the system was started. It is set once by NewStore
	// and never mutated, so it is safe to read without holding the mutex
	// (mirrors the Python oracle's SystemSnapshot.started_at field).
	StartedAt time.Time

	eventsMax int
	errorsMax int

	devices       map[string]DeviceStatus
	deviceOrder   []string
	events        []Event
	errors        []string
	components    map[string]string
	scores        map[string]float64
	lastDetection *Event
}

// NewStore creates a store bounded to eventsMax recent events and errorsMax
// recent errors (Python defaults: recent_events_max=50, recent_errors_max=20)
// and started at startedAt.
func NewStore(eventsMax, errorsMax int, startedAt time.Time) *Store {
	return &Store{
		StartedAt:  startedAt,
		eventsMax:  eventsMax,
		errorsMax:  errorsMax,
		devices:    make(map[string]DeviceStatus),
		components: make(map[string]string),
		scores:     make(map[string]float64),
	}
}

// UpdateDeviceStatus upserts a device by DeviceID. An existing device keeps
// its insertion position, mirroring Python dict semantics.
func (s *Store) UpdateDeviceStatus(status DeviceStatus) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.devices[status.DeviceID]; !ok {
		s.deviceOrder = append(s.deviceOrder, status.DeviceID)
	}
	s.devices[status.DeviceID] = status
}

// EvictDevice removes deviceID's row from the device table (and its slot in
// the insertion order). Unknown ids are a no-op. The bounded histories
// (recent events, recent errors, LastDetection) are process-wide and stay
// untouched: this bounds the PER-DEVICE table only — the orchestrator's
// device cap evicts least-recently-seen devices whose source ids (e.g. UDP
// ip:port peers) would otherwise accumulate rows forever.
func (s *Store) EvictDevice(deviceID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.devices[deviceID]; !ok {
		return
	}
	delete(s.devices, deviceID)
	s.deviceOrder = slices.DeleteFunc(s.deviceOrder, func(id string) bool { return id == deviceID })
}

// Devices returns a copy of all device statuses in insertion order.
func (s *Store) Devices() []DeviceStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]DeviceStatus, 0, len(s.deviceOrder))
	for _, id := range s.deviceOrder {
		out = append(out, s.devices[id])
	}
	return out
}

// AddEvent appends to the bounded recent-events history: beyond eventsMax the
// oldest events are dropped and the newest is last in insertion order
// (Python deque(maxlen) parity). Only "wakeword_detected" and
// "speech_detected" events pin LastDetection.
func (s *Store) AddEvent(e Event) {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.events = append(s.events, e)
	if len(s.events) > s.eventsMax {
		// Shift left rather than re-slicing so the backing array does not
		// retain references to dropped events.
		s.events = append(s.events[:0], s.events[1:]...)
	}

	switch e.EventType {
	case "wakeword_detected", "speech_detected":
		pinned := e
		s.lastDetection = &pinned
	}
}

// LastDetection returns a copy of the most recent pinned detection event,
// or nil when no detection has occurred yet.
func (s *Store) LastDetection() *Event {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lastDetection == nil {
		return nil
	}
	pinned := *s.lastDetection
	return &pinned
}

// AddError appends to the bounded recent-errors history; the most recent
// error is last (Python deque(maxlen) parity).
func (s *Store) AddError(msg string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.errors = append(s.errors, msg)
	if len(s.errors) > s.errorsMax {
		s.errors = append(s.errors[:0], s.errors[1:]...)
	}
}

// RecentErrors returns a copy of the bounded error history, most recent last.
func (s *Store) RecentErrors() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]string, len(s.errors))
	copy(out, s.errors)
	return out
}

// RecentEventsNewestFirst mirrors the Python API's history endpoint
// (adapters/api.py): reversed(list(deque)[-limit:]) — newest events first.
//
//	limit == 0  -> all events, newest first (Python's list[-0:] is the whole list)
//	limit > 0   -> the last limit events, newest first; limit >= len -> all
//	limit < 0   -> drop the first |limit| events, newest first
//
// Oracle check for limit=-2 over [e0..e4]: lst[-(-2):] == lst[2:] ==
// [e2,e3,e4], reversed == [e4,e3,e2].
func (s *Store) RecentEventsNewestFirst(limit int) []Event {
	s.mu.Lock()
	defer s.mu.Unlock()

	n := len(s.events)
	if n == 0 {
		return []Event{}
	}

	start := 0
	if limit > 0 {
		if limit < n {
			start = n - limit
		}
	} else {
		start = min(-limit, n)
	}

	out := make([]Event, 0, n-start)
	for i := n - 1; i >= start; i-- {
		out = append(out, s.events[i])
	}
	return out
}

// SetComponentStatus records a status value (ok/degraded/error) for a
// component.
func (s *Store) SetComponentStatus(name, value string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.components[name] = value
}

// ComponentStatus returns a copy of the component status map.
func (s *Store) ComponentStatus() map[string]string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]string, len(s.components))
	maps.Copy(out, s.components)
	return out
}

// UpdateWakewordScore records the latest score for a wake phrase.
func (s *Store) UpdateWakewordScore(phrase string, score float64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.scores[phrase] = score
}

// WakewordScoreboard returns a copy of the phrase → latest-score map.
func (s *Store) WakewordScoreboard() map[string]float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make(map[string]float64, len(s.scores))
	maps.Copy(out, s.scores)
	return out
}
