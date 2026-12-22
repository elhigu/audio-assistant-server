package audio

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

// TestValidateDeviceIndex pins the oracle's bounds check from
// adapters/microphone_input.py::start() (`0 <= device_index <
// len(devices)` → else ValueError). The Go port surfaces the failure
// instead of swallowing it (approved deviation #1).
func TestValidateDeviceIndex(t *testing.T) {
	const count = 3

	if err := validateDeviceIndex(-1, count); err == nil {
		t.Error("validateDeviceIndex(-1, 3) = nil, want error")
	}
	if err := validateDeviceIndex(count, count); err == nil {
		t.Errorf("validateDeviceIndex(%d, %d) = nil, want error", count, count)
	}
	for idx := 0; idx < count; idx++ {
		if err := validateDeviceIndex(idx, count); err != nil {
			t.Errorf("validateDeviceIndex(%d, %d) = %v, want nil", idx, count, err)
		}
	}
	// Zero devices (no hardware / query failure): every index is invalid.
	if err := validateDeviceIndex(0, 0); err == nil {
		t.Error("validateDeviceIndex(0, 0) = nil, want error")
	}
}

// TestMic_FramesChannelNonNilBeforeStart pins the brief's requirement that
// Frames() is usable (non-nil) before Start — consumers may wire the pump
// before the device is up.
func TestMic_FramesChannelNonNilBeforeStart(t *testing.T) {
	fake := NewFakeMic()
	if fake.Frames() == nil {
		t.Error("FakeMic.Frames() = nil before Start, want non-nil channel")
	}
	rm := NewRestartableMic(NewFakeMic(), nil, nil)
	if rm.Frames() == nil {
		t.Error("RestartableMic.Frames() = nil before Start, want non-nil channel")
	}
}

// TestFakeMic_RecordsStartedStopped mirrors the oracle's is_running flag
// transitions (start() → True, stop() → False).
func TestFakeMic_RecordsStartedStopped(t *testing.T) {
	m := NewFakeMic()
	if m.Started() {
		t.Error("Started() = true before Start")
	}
	if err := m.Start(context.Background()); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}
	if !m.Started() {
		t.Error("Started() = false after Start")
	}
	if m.StartCount() != 1 {
		t.Errorf("StartCount() = %d after first Start, want 1", m.StartCount())
	}
	if m.Stopped() {
		t.Error("Stopped() = true before Close")
	}
	if err := m.Close(); err != nil {
		t.Fatalf("Close() = %v, want nil", err)
	}
	if !m.Stopped() {
		t.Error("Stopped() = false after Close")
	}
	if m.Started() {
		t.Error("Started() = true after Close")
	}
}

// TestFakeMic_InjectFrameDeliversNormalizedFrame checks the fake's frames
// carry microphone normalization (device/source "microphone", 16 kHz mono,
// now) and that InjectFrame copies PCM so the service may retain it while
// the caller mutates its buffer.
func TestFakeMic_InjectFrameDeliversNormalizedFrame(t *testing.T) {
	m := NewFakeMic()
	if err := m.Start(context.Background()); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	pcm := []byte{0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00}
	m.InjectFrame(pcm)

	select {
	case f := <-m.Frames():
		if f.DeviceID != MicDeviceID {
			t.Errorf("DeviceID = %q, want %q", f.DeviceID, MicDeviceID)
		}
		if f.SourceKind != MicSourceKind {
			t.Errorf("SourceKind = %q, want %q", f.SourceKind, MicSourceKind)
		}
		if len(f.PCM16) != len(pcm) {
			t.Fatalf("len(PCM16) = %d, want %d", len(f.PCM16), len(pcm))
		}
		for i := range pcm {
			if f.PCM16[i] != pcm[i] {
				t.Fatalf("PCM16[%d] = %d, want %d", i, f.PCM16[i], pcm[i])
			}
		}
		if f.SampleRate != micSampleRate {
			t.Errorf("SampleRate = %d, want %d", f.SampleRate, micSampleRate)
		}
		if f.Channels != micChannels {
			t.Errorf("Channels = %d, want %d", f.Channels, micChannels)
		}
		if f.Timestamp.IsZero() {
			t.Error("Timestamp is zero, want time.Now() at injection")
		}
		// Caller mutates its original buffer after injection: the frame must
		// be unaffected (InjectFrame copied).
		pcm[0] = 0xFF
		if f.PCM16[0] != 0x01 {
			t.Errorf("frame PCM16[0] = %02x after caller mutation, want 01 (InjectFrame must copy)", f.PCM16[0])
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for injected frame")
	}
}

// TestFakeMic_InjectErrorFailsStartAndDropsFrames: a dead device makes
// Start return the injected error (surfaced, never swallowed) and stops
// delivering frames.
func TestFakeMic_InjectErrorFailsStartAndDropsFrames(t *testing.T) {
	m := NewFakeMic()
	boom := errors.New("no capture device")
	m.InjectError(boom)

	if err := m.Start(context.Background()); !errors.Is(err, boom) {
		t.Errorf("Start() = %v, want %v", err, boom)
	}
	if m.Started() {
		t.Error("Started() = true after failed Start")
	}

	m.InjectFrame([]byte{1, 2, 3, 4})
	select {
	case f := <-m.Frames():
		t.Fatalf("frame delivered after InjectError: %+v", f)
	case <-time.After(100 * time.Millisecond):
		// expected: frames are dropped once an error is injected
	}
}

// sustainedMic is a test double for the RestartableMic healthy-interval
// logic (final-review I1): each Start "streams" a frame every tick for
// liveFor, then closes its frames channel to simulate stream death (the
// fatal-error signal real Inputs use). The wrapper sees an attempt that ran
// for >= liveFor before failing.
type sustainedMic struct {
	liveFor time.Duration
	tick    time.Duration

	mu     sync.Mutex
	starts int
	frames chan Frame
}

func (m *sustainedMic) Start(_ context.Context) error {
	m.mu.Lock()
	m.starts++
	ch := make(chan Frame, 256)
	m.frames = ch
	m.mu.Unlock()

	deadline := time.Now().Add(m.liveFor)
	ticker := time.NewTicker(m.tick)
	defer ticker.Stop()
	for {
		<-ticker.C
		select {
		case ch <- Frame{DeviceID: "sustained"}:
		default: // consumer lagging: the stub never blocks
		}
		if !time.Now().Before(deadline) {
			close(ch) // stream death after sustained streaming
			return nil
		}
	}
}

func (m *sustainedMic) Frames() <-chan Frame {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.frames
}

func (m *sustainedMic) Close() error { return nil }

func (m *sustainedMic) StartCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.starts
}

// dyingMic is a test double for RestartableMic: its first failStarts Start
// calls fail; every successful Start emits one sentinel frame and, when
// killStreams is set, immediately closes its frames channel to simulate
// mid-stream death (the fatal-error signal real Inputs use).
type dyingMic struct {
	mu          sync.Mutex
	starts      int
	failStarts  int
	killStreams bool
	frames      chan Frame
}

func (m *dyingMic) Start(_ context.Context) error {
	m.mu.Lock()
	m.starts++
	if m.starts <= m.failStarts {
		m.mu.Unlock()
		return errors.New("dyingMic: transient open failure")
	}
	m.frames = make(chan Frame, 8)
	ch := m.frames
	kill := m.killStreams
	m.mu.Unlock()

	if kill {
		close(ch) // stream death right after a successful start
	} else {
		ch <- Frame{DeviceID: "sentinel"}
	}
	return nil
}

func (m *dyingMic) Frames() <-chan Frame {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.frames
}

func (m *dyingMic) Close() error { return nil }

func (m *dyingMic) StartCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.starts
}

// restartProbe collects RestartableMic restart-policy observables with
// mutex protection (handlers are distinct closures per the Task 3 review
// hygiene note; nothing here registers service handlers).
type restartProbe struct {
	mu      sync.Mutex
	sleeps  []time.Duration
	giveUps int
}

func (p *restartProbe) sleep(d time.Duration) {
	p.mu.Lock()
	p.sleeps = append(p.sleeps, d)
	p.mu.Unlock()
}

func (p *restartProbe) giveUp() {
	p.mu.Lock()
	p.giveUps++
	p.mu.Unlock()
}

func (p *restartProbe) snapshot() ([]time.Duration, int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]time.Duration(nil), p.sleeps...), p.giveUps
}

// waitForGiveUp polls until onGiveUp fired or the deadline passes.
func waitForGiveUp(t *testing.T, p *restartProbe) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		_, g := p.snapshot()
		if g > 0 || time.Now().After(deadline) {
			return
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// TestRestartableMic_RetriesThenGivesUp pins approved deviation #1: a mic
// that cannot open is retried up to 3 times with 1s/2s/4s backoff (recorded
// via the injected sleep hook — tests never sleep 7 real seconds), then
// onGiveUp fires exactly once. The failure SURFACES; it is not swallowed.
func TestRestartableMic_RetriesThenGivesUp(t *testing.T) {
	fake := NewFakeMic()
	boom := errors.New("no capture device")
	fake.InjectError(boom)

	p := &restartProbe{}
	rm := NewRestartableMic(fake, p.giveUp, p.sleep)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := rm.Start(ctx); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	waitForGiveUp(t, p)

	sleeps, giveUps := p.snapshot()
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}
	if giveUps != 1 {
		t.Errorf("onGiveUp called %d times, want exactly 1", giveUps)
	}
	if len(sleeps) != len(want) {
		t.Fatalf("backoff sleeps = %v, want %v", sleeps, want)
	}
	for i := range want {
		if sleeps[i] != want[i] {
			t.Errorf("backoff[%d] = %v, want %v", i, sleeps[i], want[i])
		}
	}
	// initial start + 3 restarts = 4 open attempts
	if got := fake.StartCount(); got != 4 {
		t.Errorf("fake StartCount() = %d, want 4 (initial + 3 restarts)", got)
	}

	// giveUp must not fire again (policy is bounded, not a hot loop)
	time.Sleep(50 * time.Millisecond)
	if _, g := p.snapshot(); g != 1 {
		t.Errorf("onGiveUp fired again after exhaustion: %d calls", g)
	}

	if err := rm.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

// TestRestartableMic_RestartsOnStreamDeath covers the fatal-error signal
// contract: when an Input's frames channel closes while running, the
// supervisor restarts it; a mic that keeps dying exhausts the policy.
func TestRestartableMic_RestartsOnStreamDeath(t *testing.T) {
	stub := &dyingMic{killStreams: true}

	p := &restartProbe{}
	rm := NewRestartableMic(stub, p.giveUp, p.sleep)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := rm.Start(ctx); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	waitForGiveUp(t, p)

	sleeps, giveUps := p.snapshot()
	if giveUps != 1 {
		t.Errorf("onGiveUp called %d times, want exactly 1", giveUps)
	}
	if len(sleeps) != 3 || sleeps[0] != time.Second || sleeps[1] != 2*time.Second || sleeps[2] != 4*time.Second {
		t.Errorf("backoff sleeps = %v, want [1s 2s 4s]", sleeps)
	}
	if got := stub.StartCount(); got != 4 {
		t.Errorf("stub StartCount() = %d, want 4 (initial + 3 restarts)", got)
	}

	if err := rm.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

// TestRestartableMic_RecoversAfterTransientFailures: a mic that fails to
// open twice recovers on the third attempt; frames flow and onGiveUp never
// fires (restarts are transparent to consumers).
func TestRestartableMic_RecoversAfterTransientFailures(t *testing.T) {
	stub := &dyingMic{failStarts: 2}

	p := &restartProbe{}
	rm := NewRestartableMic(stub, p.giveUp, p.sleep)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := rm.Start(ctx); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	select {
	case f := <-rm.Frames():
		if f.DeviceID != "sentinel" {
			t.Errorf("forwarded frame DeviceID = %q, want %q", f.DeviceID, "sentinel")
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for forwarded frame after recovery")
	}

	sleeps, giveUps := p.snapshot()
	if giveUps != 0 {
		t.Errorf("onGiveUp fired %d times, want 0 after recovery", giveUps)
	}
	if len(sleeps) != 2 || sleeps[0] != time.Second || sleeps[1] != 2*time.Second {
		t.Errorf("backoff sleeps = %v, want [1s 2s]", sleeps)
	}
	if got := stub.StartCount(); got != 3 {
		t.Errorf("stub StartCount() = %d, want 3 (2 failures + 1 success)", got)
	}

	if err := rm.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

// TestRestartableMic_HealthyIntervalResetsBudget pins the final-review I1
// fix: the restart budget is NOT lifetime. An attempt that streamed for at
// least the (injected, shortened) healthy interval resets the counter, so a
// device that dies only after long healthy runs — the pipewire-suspend
// pattern the 5s callback-silence watchdog surfaces — never exhausts the
// 3-restart cap. Before the fix the counter counted up across process
// lifetime and onGiveUp fired permanently on the 4th death.
func TestRestartableMic_HealthyIntervalResetsBudget(t *testing.T) {
	stub := &sustainedMic{liveFor: 120 * time.Millisecond, tick: 10 * time.Millisecond}

	p := &restartProbe{}
	rm := NewRestartableMicWithHealthyInterval(stub, p.giveUp, p.sleep, 40*time.Millisecond)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := rm.Start(ctx); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	// Six death cycles — more than the 3-restart budget would allow if the
	// counter never reset (initial start + 3 restarts, then give-up).
	deadline := time.Now().Add(10 * time.Second)
	for stub.StartCount() < 6 {
		if time.Now().After(deadline) {
			_, giveUps := p.snapshot()
			t.Fatalf("only %d start attempts after 10s (giveUps=%d); "+
				"healthy-interval reset must keep the supervisor restarting",
				stub.StartCount(), giveUps)
		}
		time.Sleep(5 * time.Millisecond)
	}

	// Let the supervisor settle, then assert give-up never fired.
	time.Sleep(100 * time.Millisecond)
	if _, giveUps := p.snapshot(); giveUps != 0 {
		t.Errorf("onGiveUp fired %d times, want 0 — a mic that dies only after "+
			">=40ms of sustained streaming must not exhaust the restart budget", giveUps)
	}

	if err := rm.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

// TestRestartableMic_RapidFailuresStillGiveUp pins the other side of the
// I1 fix: give-up must STILL fire on repeatedly-early failures even with
// the reset mechanism in place — a device that fails to open in
// microseconds never reaches the (generously long) healthy interval, so
// the 3-restart cap and 1s/2s/4s backoff behave exactly as approved
// deviation #1 pinned.
func TestRestartableMic_RapidFailuresStillGiveUp(t *testing.T) {
	fake := NewFakeMic()
	boom := errors.New("no capture device")
	fake.InjectError(boom)

	p := &restartProbe{}
	// A healthy interval far longer than any rapid failure can reach.
	rm := NewRestartableMicWithHealthyInterval(fake, p.giveUp, p.sleep, time.Hour)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := rm.Start(ctx); err != nil {
		t.Fatalf("Start() = %v, want nil", err)
	}

	waitForGiveUp(t, p)

	sleeps, giveUps := p.snapshot()
	if giveUps != 1 {
		t.Errorf("onGiveUp called %d times, want exactly 1", giveUps)
	}
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}
	if len(sleeps) != len(want) {
		t.Fatalf("backoff sleeps = %v, want %v", sleeps, want)
	}
	for i := range want {
		if sleeps[i] != want[i] {
			t.Errorf("backoff[%d] = %v, want %v", i, sleeps[i], want[i])
		}
	}
	if got := fake.StartCount(); got != 4 {
		t.Errorf("fake StartCount() = %d, want 4 (initial + 3 restarts)", got)
	}

	if err := rm.Close(); err != nil {
		t.Errorf("Close() = %v, want nil", err)
	}
}

// TestNewRestartableMic_DefaultsToTenMinuteHealthyInterval pins the
// production default for the injectable threshold and the non-positive
// fallback.
func TestNewRestartableMic_DefaultsToTenMinuteHealthyInterval(t *testing.T) {
	if micHealthyIntervalDefault != 10*time.Minute {
		t.Errorf("micHealthyIntervalDefault = %v, want 10m", micHealthyIntervalDefault)
	}
	rm := NewRestartableMic(NewFakeMic(), nil, nil)
	if rm.healthyInterval != micHealthyIntervalDefault {
		t.Errorf("healthyInterval = %v, want %v", rm.healthyInterval, micHealthyIntervalDefault)
	}
	// Non-positive intervals fall back to the production default.
	rm2 := NewRestartableMicWithHealthyInterval(NewFakeMic(), nil, nil, 0)
	if rm2.healthyInterval != micHealthyIntervalDefault {
		t.Errorf("healthyInterval(0) = %v, want the production default", rm2.healthyInterval)
	}
}
