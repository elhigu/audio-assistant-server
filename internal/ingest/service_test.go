package ingest

import (
	"bytes"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
)

// captureLogs swaps the default slog logger for one writing to a buffer,
// returning the buffer (restore via t.Cleanup, mirroring
// events.TestBus_SubscriberPanicIsLoggedAndContained).
func captureLogs(t *testing.T) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&buf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })
	return &buf
}

// TestServiceProcessPacketDispatchesNormalizedFrame mirrors
// test_callback_invoked_on_ingress_with_normalized_frame: on_frame handlers
// receive normalized audioFrames with real metadata. The oracle also asserts
// process_packet returned a packet (not None); the Go port has no return
// value, so acceptance is observed via dispatch + buffering.
func TestServiceProcessPacketDispatchesNormalizedFrame(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	var received []audio.Frame
	svc.OnFrame(func(f audio.Frame) { received = append(received, f) })

	svc.ProcessPacket(pcm, "udp", "")

	if len(received) != 1 {
		t.Fatalf("handler received %d frames, want 1", len(received))
	}
	f := received[0]
	if f.DeviceID != "default_device" {
		t.Errorf("DeviceID = %q, want %q", f.DeviceID, "default_device")
	}
	if !bytes.Equal(f.PCM16, pcm) {
		t.Errorf("PCM16 != input payload")
	}
	if f.SampleRate != 16000 {
		t.Errorf("SampleRate = %d, want 16000", f.SampleRate)
	}
	if f.Channels != 1 {
		t.Errorf("Channels = %d, want 1", f.Channels)
	}
	if f.SourceKind != "udp" {
		t.Errorf("SourceKind = %q, want %q", f.SourceKind, "udp")
	}
	if f.Timestamp.IsZero() {
		t.Errorf("Timestamp is zero; want the packet timestamp")
	}
	if d := svc.GetBufferDepth("default_device"); d != 1 {
		t.Errorf("GetBufferDepth = %d after one accepted packet, want 1", d)
	}
}

// TestServiceEmptyDatagramIsRejected mirrors test_empty_datagram_is_rejected:
// the oracle's process_packet(b"") is None — nothing is dispatched or
// buffered.
func TestServiceEmptyDatagramIsRejected(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	var received []audio.Frame
	svc.OnFrame(func(f audio.Frame) { received = append(received, f) })

	svc.ProcessPacket(nil, "udp", "dev")
	svc.ProcessPacket([]byte{}, "udp", "dev")

	if len(received) != 0 {
		t.Errorf("handler received %d frames for empty datagrams, want 0", len(received))
	}
	if d := svc.GetBufferDepth("dev"); d != 0 {
		t.Errorf("GetBufferDepth = %d after rejected datagrams, want 0", d)
	}
}

// TestServicePrefixOnlyDatagramIsRejected pins the service-level effect of
// the oracle's "timestamp only, no audio" guard: nothing dispatched, nothing
// buffered.
func TestServicePrefixOnlyDatagramIsRejected(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	var received []audio.Frame
	svc.OnFrame(func(f audio.Frame) { received = append(received, f) })

	svc.ProcessPacket(prefix(float64(time.Now().Unix())), "udp", "dev")

	if len(received) != 0 {
		t.Errorf("handler received %d frames for a prefix-only datagram, want 0", len(received))
	}
	if d := svc.GetBufferDepth("dev"); d != 0 {
		t.Errorf("GetBufferDepth = %d after a prefix-only datagram, want 0", d)
	}
}

// TestServicePerDeviceBufferingIsIsolated mirrors
// test_per_device_buffering_is_isolated: each device_id gets its own bounded
// buffer, and recent frames are tagged with the queried device.
func TestServicePerDeviceBufferingIsIsolated(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	for range 3 {
		svc.ProcessPacket(pcm, "udp", "device_a")
	}
	for range 2 {
		svc.ProcessPacket(pcm, "udp", "device_b")
	}

	if d := svc.GetBufferDepth("device_a"); d != 3 {
		t.Errorf("GetBufferDepth(device_a) = %d, want 3", d)
	}
	if d := svc.GetBufferDepth("device_b"); d != 2 {
		t.Errorf("GetBufferDepth(device_b) = %d, want 2", d)
	}

	framesA := svc.GetRecentFrames("device_a", 10)
	if len(framesA) != 3 {
		t.Fatalf("GetRecentFrames(device_a) returned %d frames, want 3", len(framesA))
	}
	for _, f := range framesA {
		if f.DeviceID != "device_a" {
			t.Errorf("recent frame DeviceID = %q, want %q", f.DeviceID, "device_a")
		}
	}
}

// TestServicePerDeviceBufferTrimsIndependently mirrors
// test_per_device_buffer_trims_independently: trimming one device's buffer
// does not affect another.
func TestServicePerDeviceBufferTrimsIndependently(t *testing.T) {
	svc := New("default_device", 16000, 1, 3)
	for range 10 {
		svc.ProcessPacket(pcm, "udp", "a")
	}
	svc.ProcessPacket(pcm, "udp", "b")
	if d := svc.GetBufferDepth("a"); d != 3 {
		t.Errorf("GetBufferDepth(a) = %d, want 3 (bounded trim)", d)
	}
	if d := svc.GetBufferDepth("b"); d != 1 {
		t.Errorf("GetBufferDepth(b) = %d, want 1", d)
	}
}

// TestServiceFailingHandlerIsLoggedAndDoesNotBlockOthers mirrors
// test_failing_handler_is_logged_and_does_not_block_others: handler panics
// are recovered and logged (Python: _logger.exception, "handler boom" in
// caplog), healthy handlers still receive the frame, and ProcessPacket
// returns normally.
func TestServiceFailingHandlerIsLoggedAndDoesNotBlockOthers(t *testing.T) {
	logs := captureLogs(t)

	svc := New("default_device", 16000, 1, 20)
	var received []audio.Frame
	svc.OnFrame(func(f audio.Frame) { panic("handler boom") })
	svc.OnFrame(func(f audio.Frame) { received = append(received, f) })

	svc.ProcessPacket(pcm, "udp", "")

	if len(received) != 1 {
		t.Errorf("healthy handler received %d frames, want 1", len(received))
	}
	out := logs.String()
	for _, want := range []string{"handler boom", "frame handler failed", "default_device"} {
		if !strings.Contains(out, want) {
			t.Errorf("%q not logged; log = %q", want, out)
		}
	}
}

// TestServiceRecentFramesPreservePCMDAndDeviceMetadata mirrors
// test_recent_frames_preserve_pcm_and_device_metadata: reconstructed frames
// carry intact payloads and real device ids — plus the packet timestamp the
// buffer retained. Oracle quirk mirrored deliberately: get_recent_frames
// stamps the SERVICE's source_kind, not the per-packet source that produced
// the frame (the oracle's AudioPacket does not retain the source).
func TestServiceRecentFramesPreservePCMDAndDeviceMetadata(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	svc.ProcessPacket(pcm, "microphone", "cam_1")

	frames := svc.GetRecentFrames("cam_1", 5)
	if len(frames) != 1 {
		t.Fatalf("GetRecentFrames(cam_1) returned %d frames, want 1", len(frames))
	}
	f := frames[0]
	if !bytes.Equal(f.PCM16, pcm) {
		t.Errorf("recent frame PCM16 != ingested payload")
	}
	if f.DeviceID != "cam_1" {
		t.Errorf("DeviceID = %q, want %q", f.DeviceID, "cam_1")
	}
	if f.Timestamp.IsZero() {
		t.Errorf("Timestamp is zero; want the buffered packet timestamp")
	}
	if f.SampleRate != 16000 || f.Channels != 1 {
		t.Errorf("SampleRate/Channels = %d/%d, want 16000/1", f.SampleRate, f.Channels)
	}
	if f.SourceKind != "udp" {
		t.Errorf("SourceKind = %q, want %q (oracle stamps the service's source_kind)",
			f.SourceKind, "udp")
	}
}

// TestServiceUnknownDeviceHasEmptyBuffer mirrors
// test_unknown_device_has_empty_buffer.
func TestServiceUnknownDeviceHasEmptyBuffer(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	if d := svc.GetBufferDepth("never_seen"); d != 0 {
		t.Errorf("GetBufferDepth(never_seen) = %d, want 0", d)
	}
	if frames := svc.GetRecentFrames("never_seen", 10); len(frames) != 0 {
		t.Errorf("GetRecentFrames(never_seen) returned %d frames, want 0", len(frames))
	}
}

// TestServiceOnFrameIsIdempotent mirrors the oracle's registration guard
// ("if handler not in self._frame_handlers"), deduped by code pointer per
// the events.Bus.Subscribe convention.
func TestServiceOnFrameIsIdempotent(t *testing.T) {
	svc := New("default_device", 16000, 1, 20)
	var calls int
	h := func(f audio.Frame) { calls++ }
	svc.OnFrame(h)
	svc.OnFrame(h)

	svc.ProcessPacket(pcm, "udp", "")

	if calls != 1 {
		t.Errorf("handler called %d times, want 1 (idempotent OnFrame)", calls)
	}
}

// TestServiceInvalidMaxBufferDepthLogsAndDrops pins the Go absorption of
// the oracle's lazy ValueError: Python raises ValueError("max_packets must be
// >= 1") inside process_packet on the first packet, and the UDP adapter
// catches it per packet ("ingestion failed for device_id=%s"), keeping the
// server running. The Go ProcessPacket has no error return, so the service
// logs the same string and drops the packet.
func TestServiceInvalidMaxBufferDepthLogsAndDrops(t *testing.T) {
	logs := captureLogs(t)

	svc := New("default_device", 16000, 1, 0)
	var received []audio.Frame
	svc.OnFrame(func(f audio.Frame) { received = append(received, f) })

	svc.ProcessPacket(pcm, "udp", "dev")
	svc.ProcessPacket(pcm, "udp", "dev")

	if len(received) != 0 {
		t.Errorf("handler received %d frames despite the buffer error, want 0", len(received))
	}
	if d := svc.GetBufferDepth("dev"); d != 0 {
		t.Errorf("GetBufferDepth(dev) = %d, want 0 (no buffer was created)", d)
	}
	out := logs.String()
	if n := strings.Count(out, "ingestion failed"); n != 2 {
		t.Errorf("logged %d %q lines for 2 packets, want 2 (per-packet, oracle parity); log = %q",
			n, "ingestion failed", out)
	}
	if !strings.Contains(out, "max_packets must be >= 1") {
		t.Errorf("error message not logged; log = %q", out)
	}
}

// TestServiceConcurrentProcessAndReadsNoRace exercises the access pattern
// the oracle documents ("handlers are invoked on whichever thread delivers
// packets") with Go's real threads: the UDP receiver goroutines push frames
// while readers query depths and recent frames. Run under -race.
func TestServiceConcurrentProcessAndReadsNoRace(t *testing.T) {
	svc := New("default_device", 16000, 1, 50)
	svc.OnFrame(func(f audio.Frame) {}) // no-op: delivery order/containment only

	devices := [2]string{"dev0", "dev1"}
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			dev := devices[g%2]
			for range 100 {
				svc.ProcessPacket(pcm, "udp", dev)
			}
		}()
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				svc.GetBufferDepth("dev0")
				svc.GetRecentFrames("dev1", 10)
				svc.OnFrame(func(f audio.Frame) {})
			}
		}()
	}
	wg.Wait()

	// 4 writer goroutines per device x 100 packets, bounded at 50.
	if d := svc.GetBufferDepth("dev0"); d != 50 {
		t.Errorf("GetBufferDepth(dev0) = %d, want 50", d)
	}
	if d := svc.GetBufferDepth("dev1"); d != 50 {
		t.Errorf("GetBufferDepth(dev1) = %d, want 50", d)
	}
}
