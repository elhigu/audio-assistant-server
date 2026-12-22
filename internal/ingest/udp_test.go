package ingest

import (
	"bytes"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
)

// Tests mirror the Python oracle's tests/integration/test_udp_ingress.py
// (real sockets on 127.0.0.1, port 0 → ephemeral) plus the Review-Focus
// garbage-datagram test. The oracle PCM constant is the package-level `pcm`
// from parse_test.go (b"\x00\x01" * 160).

// frameSink is a mutex-guarded frame recorder. Handlers are registered as
// function literals closing over a sink — never as method values — because
// Service.OnFrame dedupes by reflect code pointer, which conflates bound
// methods of distinct instances of the same type (Task 3 review edge).
type frameSink struct {
	mu     sync.Mutex
	frames []audio.Frame
}

func (s *frameSink) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.frames)
}

func (s *frameSink) snapshot() []audio.Frame {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]audio.Frame(nil), s.frames...)
}

// waitForCount polls until at least n frames have arrived or timeout
// (Python oracle: _wait_for, 10ms interval).
func (s *frameSink) waitForCount(n int, timeout time.Duration) bool {
	deadline := time.Now().Add(timeout)
	for {
		if s.count() >= n {
			return true
		}
		if time.Now().After(deadline) {
			return s.count() >= n
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// newTestUDPServer builds an ingestion service (the oracle's
// AudioIngestionService defaults: 16000 Hz, 1 channel, depth 50), registers
// a recording handler, and returns a UDP server bound to an ephemeral port
// on 127.0.0.1. The server is stopped via t.Cleanup.
func newTestUDPServer(t *testing.T) (*UDPServer, *frameSink, *Service) {
	t.Helper()
	svc := New("default_device", 16000, 1, 50)
	sink := &frameSink{}
	svc.OnFrame(func(f audio.Frame) {
		sink.mu.Lock()
		sink.frames = append(sink.frames, f)
		sink.mu.Unlock()
	})
	srv := NewUDPServer("127.0.0.1", 0, svc, "")
	t.Cleanup(func() { _ = srv.Stop() })
	if err := srv.Start(); err != nil {
		t.Fatalf("Start() failed: %v", err)
	}
	if srv.BoundPort() == 0 {
		t.Fatal("BoundPort() = 0 after Start; want the ephemeral port")
	}
	return srv, sink, svc
}

// sendToPCM sends one datagram to the server's bound port from a fresh
// socket (mirrors the oracle's `with socket.socket(...) as sock`).
func sendToUDP(t *testing.T, port int, data []byte) {
	t.Helper()
	conn, err := net.DialUDP("udp", nil, &net.UDPAddr{IP: net.ParseIP("127.0.0.1"), Port: port})
	if err != nil {
		t.Fatalf("sender dial failed: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	if _, err := conn.Write(data); err != nil {
		t.Fatalf("sendto failed: %v", err)
	}
}

// TestUDPRealPacketDelivery mirrors test_real_udp_packet_delivery: a
// datagram sent over a real UDP socket arrives as a normalized frame with
// byte-identical PCM, source_kind "udp", a per-peer device id, and buffer
// depth 1.
func TestUDPRealPacketDelivery(t *testing.T) {
	srv, sink, svc := newTestUDPServer(t)

	sendToUDP(t, srv.BoundPort(), pcm)

	if !sink.waitForCount(1, 3*time.Second) {
		t.Fatal("no frame delivered")
	}
	f := sink.snapshot()[0]
	if !bytes.Equal(f.PCM16, pcm) {
		t.Errorf("PCM16 is not byte-identical to the sent datagram (%d bytes)", len(f.PCM16))
	}
	if f.SourceKind != "udp" {
		t.Errorf("SourceKind = %q, want %q", f.SourceKind, "udp")
	}
	if !strings.HasPrefix(f.DeviceID, "udp:127.0.0.1:") {
		t.Errorf("DeviceID = %q, want prefix %q", f.DeviceID, "udp:127.0.0.1:")
	}
	if d := svc.GetBufferDepth(f.DeviceID); d != 1 {
		t.Errorf("GetBufferDepth(%q) = %d, want 1", f.DeviceID, d)
	}
}

// TestUDPTimestampPrefixedDatagramOverUDP mirrors
// test_timestamp_prefixed_datagram_over_udp: the 8-byte float64-epoch prefix
// survives the wire; the payload bytes stay intact and the frame timestamp
// reflects the prefix (within the oracle's 10s tolerance).
func TestUDPTimestampPrefixedDatagramOverUDP(t *testing.T) {
	srv, sink, _ := newTestUDPServer(t)

	ts := float64(time.Now().Unix())
	sendToUDP(t, srv.BoundPort(), append(prefix(ts), pcm...))

	if !sink.waitForCount(1, 3*time.Second) {
		t.Fatal("no frame delivered")
	}
	f := sink.snapshot()[0]
	if !bytes.Equal(f.PCM16, pcm) {
		t.Errorf("PCM16 is not byte-identical to the sent payload (%d bytes)", len(f.PCM16))
	}
	if delta := f.Timestamp.Sub(time.Unix(int64(ts), 0)); delta > 10*time.Second || delta < -10*time.Second {
		t.Errorf("frame timestamp off by %v from the prefix timestamp; want |delta| < 10s", delta)
	}
}

// TestUDPDistinctPeersGetDistinctDeviceBuffers mirrors
// test_distinct_peers_get_distinct_device_buffers: two sender sockets get
// two device ids and isolated per-device buffers.
func TestUDPDistinctPeersGetDistinctDeviceBuffers(t *testing.T) {
	srv, sink, svc := newTestUDPServer(t)

	sendToUDP(t, srv.BoundPort(), pcm)
	sendToUDP(t, srv.BoundPort(), pcm)

	if !sink.waitForCount(2, 3*time.Second) {
		t.Fatal("expected frames from two peers")
	}
	deviceIDs := map[string]bool{}
	for _, f := range sink.snapshot()[:2] {
		deviceIDs[f.DeviceID] = true
	}
	if len(deviceIDs) != 2 {
		t.Errorf("got %d distinct device ids for two peers, want 2 (%v)", len(deviceIDs), deviceIDs)
	}
	for id := range deviceIDs {
		if d := svc.GetBufferDepth(id); d < 1 {
			t.Errorf("GetBufferDepth(%q) = %d, want >= 1", id, d)
		}
	}
}

// TestUDPBurstDeliveryWithoutKernelBufferLoss mirrors
// test_burst_delivery_without_kernel_buffer_loss: the first frame stalls the
// handler ~1s (mimicking the one-time wakeword model load) while the sender
// pushes 120 × 2560-byte chunks every 10ms (~300KB piles up in the kernel
// receive buffer). With the default ~212KB rcvbuf, datagrams are dropped;
// the adapter's 4 MiB SO_RCVBUF enlargement (best effort, capped by
// net.core.rmem_max) is what keeps all 120. Timing is the oracle's verbatim
// (120 sends at 10ms, 1.0s stall, 10s budget); on a heavily loaded machine
// the scheduler may stretch the send cadence, but the pinned behavior — no
// kernel-buffer loss across a 1s handler stall — is unchanged.
func TestUDPBurstDeliveryWithoutKernelBufferLoss(t *testing.T) {
	svc := New("default_device", 16000, 1, 50)
	sink := &frameSink{}
	var stalled bool
	svc.OnFrame(func(f audio.Frame) {
		sink.mu.Lock()
		first := !stalled
		stalled = true
		sink.mu.Unlock()
		if first {
			time.Sleep(1 * time.Second) // mimic the one-time model-load stall
		}
		sink.mu.Lock()
		sink.frames = append(sink.frames, f)
		sink.mu.Unlock()
	})
	srv := NewUDPServer("127.0.0.1", 0, svc, "")
	t.Cleanup(func() { _ = srv.Stop() })
	if err := srv.Start(); err != nil {
		t.Fatalf("Start() failed: %v", err)
	}

	chunk := bytes.Repeat([]byte{0x00, 0x01}, 1280) // 2560 bytes = one 80ms window
	conn, err := net.DialUDP("udp", nil, &net.UDPAddr{IP: net.ParseIP("127.0.0.1"), Port: srv.BoundPort()})
	if err != nil {
		t.Fatalf("sender dial failed: %v", err)
	}
	defer conn.Close()
	for range 120 {
		if _, err := conn.Write(chunk); err != nil {
			t.Fatalf("burst send failed: %v", err)
		}
		time.Sleep(10 * time.Millisecond)
	}

	if !sink.waitForCount(120, 10*time.Second) {
		t.Fatalf("burst delivery lost packets: %d/120 arrived", sink.count())
	}
}

// TestUDPStopIsIdempotentAndClosesSocket mirrors
// test_stop_is_idempotent_and_closes_socket: Stop() twice must not raise or
// deadlock; BoundPort() resets to 0; no frames arrive after stop.
func TestUDPStopIsIdempotentAndClosesSocket(t *testing.T) {
	srv, sink, _ := newTestUDPServer(t)
	port := srv.BoundPort()

	if err := srv.Stop(); err != nil {
		t.Fatalf("first Stop() failed: %v", err)
	}
	if err := srv.Stop(); err != nil {
		t.Fatalf("second Stop() failed (must be idempotent): %v", err)
	}
	if p := srv.BoundPort(); p != 0 {
		t.Errorf("BoundPort() = %d after Stop, want 0", p)
	}

	sendToUDP(t, port, pcm)
	time.Sleep(200 * time.Millisecond)
	if n := sink.count(); n != 0 {
		t.Errorf("%d frames arrived after Stop, want 0", n)
	}
}

// TestUDPStartTwiceFails pins the oracle's RuntimeError("adapter already
// started"): starting a running adapter is an error, and the running adapter
// keeps serving.
func TestUDPStartTwiceFails(t *testing.T) {
	srv, sink, _ := newTestUDPServer(t)

	err := srv.Start()
	if err == nil {
		t.Fatal("second Start() returned nil, want error \"adapter already started\"")
	}
	if err.Error() != "adapter already started" {
		t.Errorf("second Start() error = %q, want %q", err.Error(), "adapter already started")
	}

	// The first server is still serving.
	sendToUDP(t, srv.BoundPort(), pcm)
	if !sink.waitForCount(1, 3*time.Second) {
		t.Fatal("no frame delivered after the rejected second Start")
	}
}

// TestUDP_GarbageDatagrams_DoNotBreakStream is the Review-Focus test: empty
// datagrams, odd-length garbage, and implausible-float-prefixed garbage
// between good ones must never crash or wedge the receiver loop.
//
// Oracle parity note: the oracle's sniff drops only empty datagrams and
// prefix-only datagrams — odd-length raw bytes and implausible-float
// prefixes are treated as RAW PCM and delivered as (garbage) frames. This
// test therefore pins loop survival and good-frame delivery, not a drop
// count: every delivered frame has a non-empty payload (the empty datagram
// was dropped), and good packets before AND after the garbage arrive.
func TestUDP_GarbageDatagrams_DoNotBreakStream(t *testing.T) {
	srv, sink, _ := newTestUDPServer(t)
	port := srv.BoundPort()

	conn, err := net.DialUDP("udp", nil, &net.UDPAddr{IP: net.ParseIP("127.0.0.1"), Port: port})
	if err != nil {
		t.Fatalf("sender dial failed: %v", err)
	}
	defer conn.Close()

	garbage := [][]byte{
		{},                                // empty datagram: dropped silently
		{0xDE, 0xAD, 0xBE},                // odd-length raw bytes: raw PCM (oracle parity)
		append(prefix(1e300), 0xFF, 0x01), // implausible float prefix: sniff fails → raw PCM
	}
	for _, g := range garbage {
		if _, err := conn.Write(g); err != nil {
			t.Fatalf("garbage send failed: %v", err)
		}
	}
	if _, err := conn.Write(pcm); err != nil {
		t.Fatalf("good send failed: %v", err)
	}

	good := waitFor(3*time.Second, func() bool {
		for _, f := range sink.snapshot() {
			if bytes.Equal(f.PCM16, pcm) {
				return true
			}
		}
		return false
	})
	if !good {
		t.Fatal("good packet not delivered after garbage datagrams; receiver loop broke")
	}
	for _, f := range sink.snapshot() {
		if len(f.PCM16) == 0 {
			t.Fatal("empty payload delivered; the empty datagram should have been dropped")
		}
	}

	// The server is still alive: another good packet arrives afterwards.
	before := sink.count()
	if _, err := conn.Write(pcm); err != nil {
		t.Fatalf("post-garbage send failed: %v", err)
	}
	if !waitFor(3*time.Second, func() bool { return sink.count() > before }) {
		t.Fatal("no frame delivered after the garbage burst; server is not alive")
	}
}

// TestUDPSourcePortRotationStaysCapped is the DoS fix's test: a sender
// rotating source ports (maxTrackedDevices+2 distinct sockets, one packet
// each) must leave the service's tracked-device map capped at
// maxTrackedDevices, with the oldest-silent devices evicted; the eviction
// log is throttled to one line for the burst.
func TestUDPSourcePortRotationStaysCapped(t *testing.T) {
	logs := captureLogs(t)
	srv, sink, svc := newTestUDPServer(t)

	const n = maxTrackedDevices + 2
	conns := make([]*net.UDPConn, n)
	for i := range n {
		conn, err := net.DialUDP("udp", nil, &net.UDPAddr{IP: net.ParseIP("127.0.0.1"), Port: srv.BoundPort()})
		if err != nil {
			t.Fatalf("sender %d dial failed: %v", i, err)
		}
		t.Cleanup(func() { _ = conn.Close() })
		conns[i] = conn
	}
	for i, conn := range conns {
		if _, err := conn.Write(pcm); err != nil {
			t.Fatalf("send %d failed: %v", i, err)
		}
	}
	if !sink.waitForCount(n, 5*time.Second) {
		t.Fatalf("only %d/%d frames arrived; receiver stalled", sink.count(), n)
	}

	// Frames arrive in send order (single sequential receiver), so the first
	// two device ids are the oldest-silent ones and must have been evicted.
	frames := sink.snapshot()
	svc.mu.Lock()
	defer svc.mu.Unlock()
	if len(svc.buffers) != maxTrackedDevices {
		t.Errorf("tracked devices = %d, want %d (cap)", len(svc.buffers), maxTrackedDevices)
	}
	for _, evicted := range frames[:n-maxTrackedDevices] {
		if _, ok := svc.buffers[evicted.DeviceID]; ok {
			t.Errorf("evicted device %q still tracked", evicted.DeviceID)
		}
	}
	if out := logs.String(); strings.Count(out, "evicted least-recently-seen") != 1 {
		t.Errorf("expected exactly one throttled eviction log line for the burst, got:\n%s", out)
	}
}

// waitFor polls predicate until true or timeout (Python oracle: _wait_for).
func waitFor(timeout time.Duration, predicate func() bool) bool {
	deadline := time.Now().Add(timeout)
	for {
		if predicate() {
			return true
		}
		if time.Now().After(deadline) {
			return predicate()
		}
		time.Sleep(10 * time.Millisecond)
	}
}
