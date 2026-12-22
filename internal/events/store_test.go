package events

import (
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"
)

func eventTypes(events []Event) []string {
	out := make([]string, len(events))
	for i, e := range events {
		out[i] = e.EventType
	}
	return out
}

// TestStore_StartedAt mirrors test_initializes_with_started_at: the store
// reports the start time it was constructed with.
func TestStore_StartedAt(t *testing.T) {
	started := time.Date(2026, time.December, 11, 15, 20, 0, 0, time.Local)
	store := NewStore(50, 20, started)
	if !store.StartedAt.Equal(started) {
		t.Errorf("StartedAt = %v, want %v", store.StartedAt, started)
	}
}

// TestStore_UpdateDeviceStatus mirrors test_updates_device_ingress_state:
// upsert by DeviceID, insertion order preserved on update, AudioLevelDBFS
// nil (no audio yet) and set values both round-trip.
func TestStore_UpdateDeviceStatus(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	ts := time.Date(2026, time.December, 11, 15, 20, 0, 0, time.Local)
	level := -20.0

	store.UpdateDeviceStatus(DeviceStatus{
		DeviceID:           "device_1",
		SourceKind:         "udp",
		LastSeen:           ts,
		AudioLevelDBFS:     &level,
		IngressOK:          true,
		BufferDepthPackets: 5,
	})
	store.UpdateDeviceStatus(DeviceStatus{
		DeviceID:   "device_2",
		SourceKind: "microphone",
		LastSeen:   ts,
		IngressOK:  false,
	})
	// Upsert: same DeviceID replaces in place, keeping insertion order.
	store.UpdateDeviceStatus(DeviceStatus{
		DeviceID:           "device_1",
		SourceKind:         "udp",
		LastSeen:           ts,
		AudioLevelDBFS:     &level,
		IngressOK:          true,
		BufferDepthPackets: 7,
	})

	devs := store.Devices()
	if len(devs) != 2 {
		t.Fatalf("Devices() = %d entries, want 2", len(devs))
	}
	if devs[0].DeviceID != "device_1" || devs[1].DeviceID != "device_2" {
		t.Errorf("device order = [%s %s], want [device_1 device_2]", devs[0].DeviceID, devs[1].DeviceID)
	}
	if devs[0].BufferDepthPackets != 7 {
		t.Errorf("device_1 BufferDepthPackets = %d, want 7 (upsert applied)", devs[0].BufferDepthPackets)
	}
	if devs[0].AudioLevelDBFS == nil || *devs[0].AudioLevelDBFS != -20.0 {
		t.Errorf("device_1 AudioLevelDBFS = %v, want pointer to -20.0", devs[0].AudioLevelDBFS)
	}
	if devs[1].AudioLevelDBFS != nil {
		t.Errorf("device_2 AudioLevelDBFS = %v, want nil (no audio yet)", *devs[1].AudioLevelDBFS)
	}
	if devs[1].IngressOK {
		t.Error("device_2 IngressOK = true, want false")
	}
}

// TestStore_WakewordScore mirrors test_stores_latest_wakeword_scores.
func TestStore_WakewordScore(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	store.UpdateWakewordScore("Hey Jarvis", 0.85)
	store.UpdateWakewordScore("Hey Jarvis", 0.95) // latest wins

	if got := store.WakewordScoreboard()["Hey Jarvis"]; got != 0.95 {
		t.Errorf("scoreboard[Hey Jarvis] = %v, want 0.95", got)
	}
}

// TestStore_ComponentStatus mirrors test_component_status_visible_in_snapshot.
func TestStore_ComponentStatus(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	store.SetComponentStatus("stt", "ok")
	store.SetComponentStatus("udp", "degraded")

	got := store.ComponentStatus()
	if got["stt"] != "ok" || got["udp"] != "degraded" {
		t.Errorf("ComponentStatus = %v, want stt=ok udp=degraded", got)
	}
}

// TestStore_LatestDetectionPinning mirrors test_pins_latest_detection and
// test_non_detection_events_do_not_pin_last_detection: only
// wakeword_detected and speech_detected pin LastDetection.
func TestStore_LatestDetectionPinning(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	if store.LastDetection() != nil {
		t.Fatal("LastDetection before any event = non-nil, want nil")
	}

	store.AddEvent(Event{EventType: "wakeword_detected", DeviceID: "d1", Timestamp: time.Now()})
	if ld := store.LastDetection(); ld == nil || ld.EventType != "wakeword_detected" {
		t.Fatalf("LastDetection after wakeword_detected = %v, want wakeword_detected", ld)
	}

	// Non-detection events must not disturb the pin.
	store.AddEvent(Event{EventType: "status_update", DeviceID: "d1", Timestamp: time.Now()})
	if ld := store.LastDetection(); ld == nil || ld.EventType != "wakeword_detected" {
		t.Errorf("LastDetection after status_update = %v, want still wakeword_detected", ld)
	}

	// speech_detected also pins (global constraint: only these two types).
	store.AddEvent(Event{EventType: "speech_detected", DeviceID: "d1", Timestamp: time.Now()})
	if ld := store.LastDetection(); ld == nil || ld.EventType != "speech_detected" {
		t.Errorf("LastDetection after speech_detected = %v, want speech_detected", ld)
	}
}

// TestStore_BoundsRecentEvents mirrors test_bounds_recent_event_history:
// beyond eventsMax the oldest are dropped, newest last in insertion order.
func TestStore_BoundsRecentEvents(t *testing.T) {
	store := NewStore(5, 10, time.Now())
	ts := time.Now()
	for i := range 10 {
		store.AddEvent(Event{EventType: fmt.Sprintf("e%d", i), DeviceID: "d", Timestamp: ts})
	}

	got := eventTypes(store.RecentEventsNewestFirst(100))
	want := []string{"e9", "e8", "e7", "e6", "e5"}
	if !slices.Equal(got, want) {
		t.Errorf("bounded events newest-first = %v, want %v", got, want)
	}
}

// TestStore_BoundsRecentErrors mirrors test_bounds_recent_errors: bounded to
// errorsMax with the most recent error last.
func TestStore_BoundsRecentErrors(t *testing.T) {
	store := NewStore(20, 3, time.Now())
	for i := range 10 {
		store.AddError(fmt.Sprintf("Error %d", i))
	}

	got := store.RecentErrors()
	want := []string{"Error 7", "Error 8", "Error 9"}
	if !slices.Equal(got, want) {
		t.Errorf("RecentErrors = %v, want %v (most recent last)", got, want)
	}
}

// TestStore_RecentEventsNewestFirstLimits pins the limit semantics, which
// mirror the Python API's history endpoint: reversed(list(deque)[-limit:]).
//
//	limit == 0   -> all events, newest first (Python's list[-0:] is the whole list)
//	limit > 0    -> last `limit` events, newest first; limit >= len -> all
//	limit < 0    -> drop the first |limit| events, then newest first
//
// Verified against the oracle: for [e0..e4], lst[-(-2):] == lst[2:] ==
// [e2,e3,e4], reversed == [e4,e3,e2].
func TestStore_RecentEventsNewestFirstLimits(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	ts := time.Now()
	for i := range 5 {
		store.AddEvent(Event{EventType: fmt.Sprintf("e%d", i), DeviceID: "d", Timestamp: ts})
	}

	cases := []struct {
		name  string
		limit int
		want  []string
	}{
		{"limit 0 is all events", 0, []string{"e4", "e3", "e2", "e1", "e0"}},
		{"limit 2 newest first", 2, []string{"e4", "e3"}},
		{"limit == len is all", 5, []string{"e4", "e3", "e2", "e1", "e0"}},
		{"limit > len is all", 10, []string{"e4", "e3", "e2", "e1", "e0"}},
		{"negative drops first |limit| then reverses", -2, []string{"e4", "e3", "e2"}},
		{"very negative is empty", -10, []string{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := eventTypes(store.RecentEventsNewestFirst(tc.limit))
			if !slices.Equal(got, tc.want) {
				t.Errorf("RecentEventsNewestFirst(%d) = %v, want %v", tc.limit, got, tc.want)
			}
		})
	}
}

// TestStore_LastDetectionReturnsCopy: mutating the returned pointer must
// not corrupt stored state.
func TestStore_LastDetectionReturnsCopy(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	store.AddEvent(Event{EventType: "wakeword_detected", DeviceID: "d1", Timestamp: time.Now()})

	ld := store.LastDetection()
	ld.EventType = "corrupted"

	if got := store.LastDetection(); got == nil || got.EventType != "wakeword_detected" {
		t.Errorf("LastDetection after mutating a returned copy = %v, want wakeword_detected", got)
	}
}

// TestStore_GettersReturnCopies mirrors test_snapshot_collections_are_copies:
// mutating every returned collection must not corrupt store state.
func TestStore_GettersReturnCopies(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	ts := time.Now()
	store.AddEvent(Event{EventType: "wakeword_detected", DeviceID: "d1", Timestamp: ts})
	store.AddError("e1")
	store.SetComponentStatus("stt", "ok")
	store.UpdateWakewordScore("Hey Jarvis", 0.8)
	store.UpdateDeviceStatus(DeviceStatus{DeviceID: "device_1", SourceKind: "udp", LastSeen: ts})

	evs := store.RecentEventsNewestFirst(10)
	evs[0] = Event{}
	errs := store.RecentErrors()
	errs[0] = "corrupted"
	comps := store.ComponentStatus()
	comps["stt"] = "corrupted"
	scores := store.WakewordScoreboard()
	scores["Hey Jarvis"] = 99.0
	devs := store.Devices()
	devs[0].DeviceID = "corrupted"

	if got := eventTypes(store.RecentEventsNewestFirst(10)); !slices.Equal(got, []string{"wakeword_detected"}) {
		t.Errorf("recent events after mutating returned slice = %v", got)
	}
	if got := store.RecentErrors(); !slices.Equal(got, []string{"e1"}) {
		t.Errorf("recent errors after mutating returned slice = %v", got)
	}
	if got := store.ComponentStatus()["stt"]; got != "ok" {
		t.Errorf("component status after mutating returned map = %q", got)
	}
	if got := store.WakewordScoreboard()["Hey Jarvis"]; got != 0.8 {
		t.Errorf("scoreboard after mutating returned map = %v", got)
	}
	if got := store.Devices(); len(got) != 1 || got[0].DeviceID != "device_1" {
		t.Errorf("devices after mutating returned slice = %v", got)
	}
}

// TestStore_ConcurrentAccess_NoRace exercises all store methods from
// multiple goroutines under -race.
func TestStore_ConcurrentAccess_NoRace(t *testing.T) {
	store := NewStore(50, 20, time.Now())
	ts := time.Now()

	var wg sync.WaitGroup
	for w := range 4 {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for i := range 50 {
				store.AddEvent(Event{
					EventType: fmt.Sprintf("w%d-e%d", w, i),
					DeviceID:  "d",
					Timestamp: ts,
				})
				store.AddError(fmt.Sprintf("err-%d-%d", w, i))
				store.UpdateWakewordScore("Hey Jarvis", float64(i))
				store.SetComponentStatus("stt", "ok")
				store.UpdateDeviceStatus(DeviceStatus{
					DeviceID:   fmt.Sprintf("dev-%d", w),
					SourceKind: "udp",
					LastSeen:   ts,
				})
				_ = store.RecentEventsNewestFirst(10)
				_ = store.RecentErrors()
				_ = store.ComponentStatus()
				_ = store.WakewordScoreboard()
				_ = store.Devices()
				_ = store.LastDetection()
				_ = store.StartedAt
			}
		}(w)
	}
	wg.Wait()

	if len(store.Devices()) != 4 {
		t.Errorf("devices = %d, want 4", len(store.Devices()))
	}
	if n := len(store.RecentErrors()); n != 20 {
		t.Errorf("recent errors = %d, want bounded 20", n)
	}
}
