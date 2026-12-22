// This file is part of package ingest; see parse.go for the package doc.
//
// TestMic_FailureSurfacesNotSwallows lives HERE (not internal/audio/
// mic_test.go) because it drives the real ingest.Service through
// audio.Input — an in-package audio test cannot import ingest without an
// import cycle (audio must not depend on ingest; ingest already imports
// audio for Frame). The pump itself is owned by package ingest, so its
// named test sits beside it.
package ingest

import (
	"bytes"
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
)

// TestMic_FailureSurfacesNotSwallows pins the Task 5 Review Focus:
// "microphone enabled but device missing/errors → server starts, survives,
// ingress_ok:false — failures must SURFACE, never be swallowed."
//
//   - Part 1 (healthy path): the pump delivers normalized microphone frames
//     into the ingestion service — same core path as UDP, device "microphone".
//   - Part 2 (failure path): a mic that cannot open is retried 3× with
//     1s/2s/4s backoff (injected sleep hook — no real 7s waits) and then
//     fires onGiveUp exactly once: the seam Task 15 wires to
//     DeviceStatus{device_id:"microphone", ingress_ok:false} + ERROR log.
//     The supervisor never crashes, panics, or blocks the caller.
func TestMic_FailureSurfacesNotSwallows(t *testing.T) {
	t.Run("healthy mic frames reach the service normalized", func(t *testing.T) {
		svc := New("udp", 16000, 1, 50)

		// Distinct closure per the Task 3 review hygiene note: the service's
		// OnFrame dedupe uses reflect code pointers, so handlers must be
		// registered as function literals, never methods on a shared type.
		got := make(chan audio.Frame, 4)
		svc.OnFrame(func(f audio.Frame) { got <- f })

		mic := audio.NewFakeMic()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		if err := mic.Start(ctx); err != nil {
			t.Fatalf("FakeMic.Start() = %v, want nil", err)
		}

		pumpDone := make(chan struct{})
		go func() {
			defer close(pumpDone)
			Pump(ctx, mic, svc, audio.MicDeviceID)
		}()

		pcm := []byte{0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x04, 0x00}
		mic.InjectFrame(pcm)

		select {
		case f := <-got:
			if f.DeviceID != audio.MicDeviceID {
				t.Errorf("DeviceID = %q, want %q", f.DeviceID, audio.MicDeviceID)
			}
			if f.SourceKind != audio.MicSourceKind {
				t.Errorf("SourceKind = %q, want %q", f.SourceKind, audio.MicSourceKind)
			}
			if !bytes.Equal(f.PCM16, pcm) {
				t.Errorf("PCM16 = %x, want %x", f.PCM16, pcm)
			}
			if f.SampleRate != 16000 || f.Channels != 1 {
				t.Errorf("frame geometry = (%d Hz, %d ch), want (16000, 1)", f.SampleRate, f.Channels)
			}
			if f.Timestamp.IsZero() {
				t.Error("Timestamp is zero, want receive time")
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for pumped frame at service handler")
		}

		// The packet also landed in the per-device ring buffer.
		if depth := svc.GetBufferDepth(audio.MicDeviceID); depth != 1 {
			t.Errorf("GetBufferDepth(%q) = %d, want 1", audio.MicDeviceID, depth)
		}

		// Cancelling ctx stops the pump: no goroutine left behind.
		cancel()
		select {
		case <-pumpDone:
		case <-time.After(2 * time.Second):
			t.Fatal("Pump did not exit after context cancellation")
		}
	})

	t.Run("dead mic surfaces: 3 restarts then onGiveUp, server survives", func(t *testing.T) {
		mic := audio.NewFakeMic()
		boom := errors.New("no capture device")
		mic.InjectError(boom)

		var mu sync.Mutex
		var sleeps []time.Duration
		giveUps := 0
		rm := audio.NewRestartableMic(mic,
			func() { mu.Lock(); giveUps++; mu.Unlock() },
			func(d time.Duration) { mu.Lock(); sleeps = append(sleeps, d); mu.Unlock() },
		)

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		// Start returns immediately even though the device is dead: the
		// server (caller) is never blocked or crashed by a mic failure.
		if err := rm.Start(ctx); err != nil {
			t.Fatalf("RestartableMic.Start() = %v, want nil", err)
		}

		deadline := time.Now().Add(2 * time.Second)
		for {
			mu.Lock()
			g := giveUps
			mu.Unlock()
			if g > 0 || time.Now().After(deadline) {
				break
			}
			time.Sleep(2 * time.Millisecond)
		}

		mu.Lock()
		g := giveUps
		s := append([]time.Duration(nil), sleeps...)
		mu.Unlock()

		if g != 1 {
			t.Errorf("onGiveUp called %d times, want exactly 1 (failure must surface once, bounded)", g)
		}
		want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}
		if len(s) != len(want) {
			t.Fatalf("backoff sleeps = %v, want %v", s, want)
		}
		for i := range want {
			if s[i] != want[i] {
				t.Errorf("backoff[%d] = %v, want %v", i, s[i], want[i])
			}
		}
		if sc := mic.StartCount(); sc != 4 {
			t.Errorf("mic StartCount() = %d, want 4 (initial open + 3 restarts)", sc)
		}

		// The failure is surfaced but contained: closing the wrapper after
		// exhaustion is clean, and the frames channel stays usable.
		if err := rm.Close(); err != nil {
			t.Errorf("Close() = %v, want nil", err)
		}
		if rm.Frames() == nil {
			t.Error("Frames() = nil after Close, want stable channel")
		}
	})
}
