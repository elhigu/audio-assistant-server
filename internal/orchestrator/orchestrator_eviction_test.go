package orchestrator

// The device table is bounded: the UDP server is built with an empty device
// id, so every source ip:port mints its own device id and a sender restarting
// into new ephemeral ports would grow the orchestrator's device table without
// bound — one pipeline goroutine + 1024-frame channel, one wake-word scorer
// with up to five ONNX sessions, and one store row per id, all kept forever
// (ingest only bounds ITS OWN buffers). The orchestrator's seam is the bounded
// device table: at the cap, a NEW id is admitted only by evicting a device
// idle beyond Config.DeviceIdleEvict (VAD closed, wake-word Evict, store row
// evicted — never the microphone's — goroutine exited); with no idle device
// the new id is rejected with a rate-limited WARN. Actively streaming
// pipelines are never evicted, and the cleanup never holds the device-table
// lock across the blocking wake-word Evict.
//
// Sequential feeds make admission order deterministic (first-come wins), so
// surviving membership is pinned exactly; only the order-agnostic
// waitGoroutinesStable bound needs no such pinning.

import (
	"fmt"
	"log/slog"
	"runtime"
	"strings"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/events"
)

// deviceTableLen reads the orchestrator's tracked-device count (mu-guarded).
func deviceTableLen(o *Orchestrator) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return len(o.devices)
}

// evictTotalOf reads the orchestrator's cumulative eviction count (mu-guarded).
func evictTotalOf(o *Orchestrator) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.evictTotal
}

// waitGoroutinesStable polls NumGoroutine until two samples one interval
// apart are equal. Callers must guarantee no NEW goroutines can spawn (the
// count is then monotonically non-increasing, so stability is permanent —
// no false plateau mid-churn).
func waitGoroutinesStable(t *testing.T, interval time.Duration, deadline time.Time) int {
	t.Helper()
	last := -1
	for {
		n := runtime.NumGoroutine()
		if n == last {
			return n
		}
		last = n
		if time.Now().After(deadline) {
			t.Fatalf("goroutine count not stable after %v (last %d)", interval, n)
		}
		time.Sleep(interval)
	}
}

// waitStoreRows polls until the store holds exactly the ids in want (no
// more, no fewer), failing the test at the deadline.
func waitStoreRows(t *testing.T, store *events.Store, want []string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		devs := store.Devices()
		if len(devs) == len(want) {
			have := make(map[string]bool, len(devs))
			for _, d := range devs {
				have[d.DeviceID] = true
			}
			ok := true
			for _, id := range want {
				if !have[id] {
					ok = false
					break
				}
			}
			if ok {
				return
			}
		}
		if time.Now().After(deadline) {
			ids := make([]string, 0, len(devs))
			for _, d := range devs {
				ids = append(ids, d.DeviceID)
			}
			t.Fatalf("store device rows = %v, want exactly %v", ids, want)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// camIDs returns the cam_%02d ids the rotation tests feed, cam_00..cam_(n-1).
func camIDs(n int) []string {
	ids := make([]string, n)
	for i := range ids {
		ids[i] = fmt.Sprintf("cam_%02d", i)
	}
	return ids
}

// countMsgs counts captured log lines containing substr.
func countMsgs(h *captureHandler, substr string) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, m := range h.msgs {
		if strings.Contains(m, substr) {
			n++
		}
	}
	return n
}

func TestOrchestrator_DeviceRotation_StaysBounded(t *testing.T) {
	// No trigger: this test is about device lifecycle, not captures.
	h := build(t, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	base := runtime.NumGoroutine()
	t0 := time.Now()

	// 40 distinct device ids (= 40 ephemeral source ports), 2 full rounds,
	// every feed FRESH (default idle threshold ≫ test duration): nothing may
	// be evicted — the first 16 ids win the table, every later id is rejected,
	// and round 2 only refreshes lastSeen of the survivors.
	const ids = 40
	for r := 0; r < 2; r++ {
		for i := 0; i < ids; i++ {
			feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x20+i), t0.Add(time.Duration(r*ids+i)*testStep))
		}
	}

	if n := evictTotalOf(o); n != 0 {
		t.Fatalf("evictions = %d after %d rotations of fresh devices, want 0 — no device is idle, so none may be evicted", n, ids*2)
	}
	if n := deviceTableLen(o); n != 16 {
		t.Fatalf("device table = %d entries after %d rotations, want the cap 16", n, ids*2)
	}
	for _, id := range []string{"cam_16", "cam_39"} {
		o.mu.Lock()
		_, admitted := o.devices[id]
		o.mu.Unlock()
		if admitted {
			t.Errorf("%s was admitted past the cap — a fresh device was evicted to make room", id)
		}
	}

	// Goroutine bound: with feeding complete, nothing new can spawn, so the
	// count is monotonically non-increasing; the survivors + worker + recorder
	// must fit the cap.
	n := waitGoroutinesStable(t, 50*time.Millisecond, time.Now().Add(5*time.Second))
	if n > base+16+8 {
		t.Errorf("goroutines = %d (base %d), want <= cap %d + small slack: device pipelines leaked", n, base, 16)
	}

	// Store bound: only admitted ids ever ran a pipeline, so the rows converge
	// to exactly the first 16 — rejected ids never appear.
	waitStoreRows(t, h.store, camIDs(16))

	// Nothing was evicted, so the wake-word scorer was never asked to release
	// anything.
	if ev := h.ww.evictSnapshot(); len(ev) != 0 {
		t.Errorf("wake-word Evict calls = %v, want none — fresh devices are never evicted", ev)
	}
}

func TestOrchestrator_EvictedDeviceRearrival_RecreatesPipeline(t *testing.T) {
	// A device evicted for idleness may come back (same id, e.g. a port that
	// reappears): the arrival must recreate its pipeline — evicting the next
	// idle victim while the cap is full — never grow past the cap.
	h := buildWithCfg(t, func(c *Config) { c.DeviceIdleEvict = 20 * time.Millisecond }, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	t0 := time.Now()

	for i := 0; i < 16; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x20+i), t0)
	}
	time.Sleep(40 * time.Millisecond) // every pipeline passes the idle age

	// A new id arrives: the oldest idle device (cam_00) makes room.
	feed(o, "cam_20", 1, 0x60, t0)
	// The evicted id comes back while the cap is still full: cam_00 is
	// recreated, evicting the next idle victim (cam_01).
	tRearr := time.Now()
	feed(o, "cam_00", 1, 0x42, tRearr)

	if n := deviceTableLen(o); n != 16 {
		t.Fatalf("device table = %d after re-arrival, want 16 (re-arrival must not grow the table)", n)
	}
	o.mu.Lock()
	_, back := o.devices["cam_00"]
	_, evicted := o.devices["cam_01"]
	o.mu.Unlock()
	if !back {
		t.Fatal("re-arrived device cam_00 has no pipeline in the device table")
	}
	if evicted {
		t.Error("cam_01 survived — the re-arrival evicted nothing")
	}
	if n := evictTotalOf(o); n != 2 {
		t.Errorf("evictions = %d, want 2 (cam_00 for cam_20, cam_01 for cam_00's re-arrival)", n)
	}
	waitDeviceLastSeen(t, h.store, "cam_00", tRearr)

	// Store converges to the cap: cam_00 (recreated), cam_02..cam_15, cam_20.
	want := []string{"cam_00", "cam_20"}
	for i := 2; i < 16; i++ {
		want = append(want, fmt.Sprintf("cam_%02d", i))
	}
	waitStoreRows(t, h.store, want)
	// cam_01's release is deterministic (its Evict precedes the store-row
	// deletion convergence waited for above). cam_00's first cleanup may be
	// skipped by the reborn guard — the re-arrival can beat the old
	// goroutine's claim, and the new incarnation then owns the id.
	if ev := h.ww.evictSnapshot(); !ev["cam_01"] {
		t.Errorf("wake-word Evict snapshot = %v, want cam_01 released", ev)
	}
}

func TestOrchestrator_ActiveDevicesAreNeverEvicted(t *testing.T) {
	// The exact failure: 17 devices streaming through a cap-16 table evicted
	// the least-recently-seen — an ACTIVE pipeline — per new id, so no scorer
	// ever accumulated audio and every survivor churned its ONNX sessions.
	h := build(t, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	t0 := time.Now()
	for i := 0; i < 17; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x20+i), t0)
	}
	if n := evictTotalOf(o); n != 0 {
		t.Fatalf("evictions = %d with 17 freshly-fed devices, want 0 — no device is idle, so none may be evicted", n)
	}
	if n := deviceTableLen(o); n != 16 {
		t.Fatalf("device table = %d, want the cap 16 (the 17th id is rejected, not admitted)", n)
	}
	o.mu.Lock()
	_, admitted := o.devices["cam_16"]
	_, kept := o.devices["cam_00"]
	o.mu.Unlock()
	if admitted {
		t.Error("cam_16 was admitted past the cap — an active device was evicted to make room")
	}
	if !kept {
		t.Error("cam_00 was evicted although every device is active")
	}
	waitStoreRows(t, h.store, camIDs(16))
}

func TestOrchestrator_IdleDeviceMakesRoom(t *testing.T) {
	// The complementary bound: a device unseen beyond the idle threshold IS
	// the eviction victim, so a new id is never rejected while an idle device
	// exists.
	h := buildWithCfg(t, func(c *Config) { c.DeviceIdleEvict = 20 * time.Millisecond }, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	t0 := time.Now()
	feed(o, "cam_idle", 1, 0x30, t0)
	time.Sleep(40 * time.Millisecond) // cam_idle passes the idle age
	for i := 0; i < 15; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x40+i), t0)
	}
	if n := deviceTableLen(o); n != 16 {
		t.Fatalf("device table = %d, want 16", n)
	}
	feed(o, "cam_new", 1, 0x60, t0)
	if n := evictTotalOf(o); n != 1 {
		t.Fatalf("evictions = %d, want 1 — the idle device makes room for the new id", n)
	}
	o.mu.Lock()
	_, idle := o.devices["cam_idle"]
	_, fresh := o.devices["cam_new"]
	o.mu.Unlock()
	if idle {
		t.Error("cam_idle survived although it passed the idle age")
	}
	if !fresh {
		t.Error("cam_new was rejected although an idle device existed")
	}
}

func TestOrchestrator_RejectionLoggedOncePerInterval(t *testing.T) {
	// A rejected id must surface (the receiver deserves a line) but a
	// port-rotation storm must not flood the logs: one rate-limited WARN for
	// all rejections within the interval.
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })
	o := build(t, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs()).orch
	t0 := time.Now()
	for i := 0; i < 20; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x20+i), t0)
	}
	if n := countMsgs(h, "rejecting"); n != 1 {
		t.Errorf("rejection WARN lines = %d, want exactly 1 — the 4 rejected ids (cam_16..cam_19) must log once per interval", n)
	}
}

func TestOrchestrator_EvictionNeverRemovesMicStoreRow(t *testing.T) {
	// The microphone's store row is user-facing device state: an evicted idle
	// mic must release its wake-word scorer, but the row must survive — a
	// failed mic disappearing from the device list is the failure.
	h := buildWithCfg(t, func(c *Config) { c.DeviceIdleEvict = 20 * time.Millisecond }, &fakeWW{}, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	t0 := time.Now()
	feed(o, audio.MicDeviceID, 1, 0x11, t0)
	waitDeviceLastSeen(t, h.store, audio.MicDeviceID, t0) // the row exists before the eviction
	time.Sleep(40 * time.Millisecond)                     // the mic passes the idle age
	for i := 0; i < 15; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x40+i), t0)
	}
	feed(o, "cam_new", 1, 0x60, t0) // the idle mic is the eviction victim
	deadline := time.Now().Add(3 * time.Second)
	for {
		if h.ww.evictSnapshot()[audio.MicDeviceID] {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the idle microphone was never released by wake-word Evict")
		}
		time.Sleep(2 * time.Millisecond)
	}
	// The mic's row must still be there once the store settles: 15 cams +
	// cam_new + the mic = 17 rows, and the mic survives.
	waitStoreRows(t, h.store, append(camIDs(15), "cam_new", audio.MicDeviceID))
}

func TestOrchestrator_EvictRunsOutsideDeviceLock(t *testing.T) {
	// The cleanup's wake-word Evict waits on the scorer's lock, which Process
	// holds across a lazy model load — deviceGone must NOT hold the device
	// table's mu across it, or the UDP receiver and the mic pump stall in
	// OnFrame despite its never-blocks contract.
	ww := &fakeWW{evictBlock: make(chan struct{}), evictStarted: make(chan struct{})}
	h := buildWithCfg(t, func(c *Config) { c.DeviceIdleEvict = 20 * time.Millisecond }, ww, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := h.orch
	t0 := time.Now()
	feed(o, "cam_idle", 1, 0x30, t0)
	time.Sleep(40 * time.Millisecond)
	for i := 0; i < 15; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x40+i), t0)
	}
	feed(o, "cam_new", 1, 0x60, t0) // evicts the idle cam_idle
	select {
	case <-ww.evictStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("the evicted pipeline never reached wake-word Evict")
	}
	// Evict is blocked; OnFrame for a new id must still return promptly.
	done := make(chan struct{})
	go func() {
		defer close(done)
		feed(o, "cam_next", 1, 0x70, t0)
	}()
	select {
	case <-done:
	case <-time.After(200 * time.Millisecond):
		t.Error("OnFrame blocked while the evicted device's Evict was still running — the device lock is held across it")
	}
	close(ww.evictBlock)
	deadline := time.Now().Add(3 * time.Second)
	for {
		if ww.evictSnapshot()["cam_idle"] {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("cam_idle never released by wake-word Evict")
		}
		time.Sleep(2 * time.Millisecond)
	}
	<-done
}

func TestOrchestrator_EvacuatingFramesWarnOncePerInterval(t *testing.T) {
	// A frame arriving for an id whose cleanup is in flight (evacuating) is
	// dropped unprocessed — the drop must surface: a rate-limited WARN
	// (first drop, then at most one per evictLogInterval) carrying the
	// cumulative count. A silent drop hid frames vanishing in the evac
	// window while a port-rotation storm re-feeds the id.
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })
	origInterval := evictLogInterval
	evictLogInterval = 200 * time.Millisecond
	t.Cleanup(func() { evictLogInterval = origInterval })

	ww := &fakeWW{evictBlock: make(chan struct{}), evictStarted: make(chan struct{})}
	hh := buildWithCfg(t, func(c *Config) { c.DeviceIdleEvict = 20 * time.Millisecond }, ww, &vadTracker{}, &fakeTranscriber{}, nil, detectionProbs())
	o := hh.orch
	t0 := time.Now()
	feed(o, "cam_idle", 1, 0x30, t0)
	time.Sleep(40 * time.Millisecond) // cam_idle passes the idle age
	for i := 0; i < 15; i++ {
		feed(o, fmt.Sprintf("cam_%02d", i), 1, byte(0x40+i), t0)
	}
	feed(o, "cam_new", 1, 0x60, t0) // evicts cam_idle; its Evict blocks
	select {
	case <-ww.evictStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("the evicted pipeline never reached wake-word Evict")
	}
	// The evac window is open (evacuating[cam_idle] set, Evict blocked):
	// frames for the id are dropped — exactly ONE warn within the interval.
	for i := 0; i < 5; i++ {
		feed(o, "cam_idle", 1, 0x30, t0)
	}
	if n := countMsgs(h, "mid-evacuation"); n != 1 {
		t.Errorf("evac-drop WARN lines = %d, want 1 (rate-limited per interval)", n)
	}

	time.Sleep(300 * time.Millisecond) // > evictLogInterval
	feed(o, "cam_idle", 1, 0x30, t0)
	if n := countMsgs(h, "mid-evacuation"); n != 2 {
		t.Errorf("evac-drop WARN lines = %d, want 2 (one per interval)", n)
	}
	close(ww.evictBlock)
}
