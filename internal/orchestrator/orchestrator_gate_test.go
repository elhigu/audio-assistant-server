package orchestrator

import (
	"bytes"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/events"
	"audioserver/internal/wakeword"
)

// fakeGate is the half-duplex gate test double: a per-device pause map.
type fakeGate struct {
	mu     sync.Mutex
	paused map[string]bool
}

func (g *fakeGate) Paused(deviceID string) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.paused[deviceID]
}

func (g *fakeGate) set(deviceID string, v bool) {
	g.mu.Lock()
	g.paused[deviceID] = v
	g.mu.Unlock()
}

// gateHarness builds an orchestrator with a PlaybackGate wired.
func gateHarness(t *testing.T, gate Gate) (*Orchestrator, *events.Store, *eventRecorder, *fakeWW) {
	t.Helper()
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	cfg := testConfig()
	cfg.PlaybackGate = gate
	o := New(cfg, store, bus, ww, (&vadTracker{}).factory(nil), &fakeTranscriber{}, nil, nil, nil)
	t.Cleanup(o.Shutdown)
	return o, store, rec, ww
}

func sendGateFrame(t *testing.T, o *Orchestrator, deviceID string, at time.Time) {
	t.Helper()
	o.OnFrame(audio.Frame{
		DeviceID:   deviceID,
		Timestamp:  at,
		PCM16:      bytes.Repeat([]byte{1}, testFrameSize),
		SampleRate: 16000,
		Channels:   1,
		SourceKind: "udp",
	})
}

func TestGate_PausesProcessingOncePerTransition(t *testing.T) {
	gate := &fakeGate{paused: map[string]bool{}}
	o, store, rec, ww := gateHarness(t, gate)
	t0 := time.Now()
	gate.set("cam_g", true)

	// Three frames while paused: none may reach the wakeword scorer, none
	// counts as a drop, and the pause transition publishes exactly once.
	for i := 0; i < 3; i++ {
		sendGateFrame(t, o, "cam_g", t0.Add(time.Duration(i)*testStep))
	}
	e := rec.waitFor(t, "playback_paused")
	if e.DeviceID != "cam_g" {
		t.Errorf("playback_paused device = %q, want cam_g", e.DeviceID)
	}
	time.Sleep(50 * time.Millisecond) // give the pipeline time to (not) process
	if n := wwCalls(ww, "cam_g"); n != 0 {
		t.Errorf("wakeword scored %d times while paused, want 0", n)
	}
	if d := o.Drops("cam_g"); d != 0 {
		t.Errorf("Drops = %d while paused, want 0 (gated frames are not error drops)", d)
	}
	if got := rec.ofType("playback_paused"); len(got) != 1 {
		t.Errorf("playback_paused count = %d, want exactly 1", len(got))
	}
	// No device status while paused (ingestion paused = the frame is not
	// processed at all).
	if st := deviceStatus(store, "cam_g"); st.DeviceID != "" {
		t.Errorf("device status published while paused: %+v", st)
	}

	// Resume: the next frame is processed and publishes the resume once.
	gate.set("cam_g", false)
	sendGateFrame(t, o, "cam_g", t0.Add(3*testStep))
	waitDeviceLastSeen(t, store, "cam_g", t0.Add(3*testStep))
	if e := rec.waitFor(t, "playback_resumed"); e.DeviceID != "cam_g" {
		t.Errorf("playback_resumed device = %q, want cam_g", e.DeviceID)
	}
	// Steady state: more frames neither re-publish transitions nor pause.
	sendGateFrame(t, o, "cam_g", t0.Add(4*testStep))
	waitDeviceLastSeen(t, store, "cam_g", t0.Add(4*testStep))
	time.Sleep(50 * time.Millisecond)
	if got := rec.ofType("playback_paused"); len(got) != 1 {
		t.Errorf("playback_paused count after resume = %d, want still 1", len(got))
	}
	if got := rec.ofType("playback_resumed"); len(got) != 1 {
		t.Errorf("playback_resumed count = %d, want exactly 1", len(got))
	}
}

// wwCalls counts fakeWW scorer calls for a device.
func wwCalls(w *fakeWW, deviceID string) int {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.calls[deviceID]
}

// deviceStatus finds a device's status in the store (zero value if absent).
func deviceStatus(store *events.Store, deviceID string) events.DeviceStatus {
	for _, d := range store.Devices() {
		if d.DeviceID == deviceID {
			return d
		}
	}
	return events.DeviceStatus{}
}

func TestGate_NoGateNeverPauses(t *testing.T) {
	// A nil PlaybackGate (today's wiring) is an absolute no-op: frames
	// process and no playback_* events ever appear.
	o, store, rec, _ := gateHarness(t, nil)
	t0 := time.Now()
	sendGateFrame(t, o, "cam_n", t0)
	waitDeviceLastSeen(t, store, "cam_n", t0)
	time.Sleep(50 * time.Millisecond)
	if got := append(rec.ofType("playback_paused"), rec.ofType("playback_resumed")...); len(got) != 0 {
		t.Errorf("no-gate run published playback events: %d", len(got))
	}
}
