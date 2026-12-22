package api

// WebSocket event-stream tests, mirroring the Python oracle's
// tests/integration/test_websocket_events.py adapted to the
// github.com/coder/websocket dialer over an httptest server: raw-text
// ping/pong (NOT JSON), the exact {"type":"event","data":<Event>} envelope
// with the twelve contract keys, publish-order delivery, and
// disconnect → subsequent publish a silent no-op with no goroutine leak.
//
// Synchronization: every test that publishes performs the ping/pong
// handshake first. Receiving "pong" proves the server has registered the
// connection with the hub (registration happens before the read loop that
// answers pings), so the subsequent Publish cannot race the subscription.

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"net/http/httptest"
	"reflect"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"audioserver/internal/events"
)

// dialWS opens a WebSocket connection to the harness server's /ws/events.
func dialWS(t *testing.T, srv *httptest.Server) *websocket.Conn {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	url := "ws://" + strings.TrimPrefix(srv.URL, "http://") + "/ws/events"
	// Dial itself fails if the handshake/upgrade did not complete.
	conn, _, err := websocket.Dial(ctx, url, nil)
	if err != nil {
		t.Fatalf("websocket dial: %v", err)
	}
	t.Cleanup(func() { conn.CloseNow() })
	return conn
}

// syncHandshake performs the ping/pong round-trip that doubles as
// connection-registration synchronization (see the package comment).
func syncHandshake(t *testing.T, conn *websocket.Conn) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := conn.Write(ctx, websocket.MessageText, []byte("ping")); err != nil {
		t.Fatalf("send ping: %v", err)
	}
	typ, data, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("read pong: %v", err)
	}
	if typ != websocket.MessageText || string(data) != "pong" {
		t.Fatalf("handshake reply = %q (%v), want raw text pong", data, typ)
	}
}

// readFrame reads the next message with a generous timeout.
func readFrame(t *testing.T, conn *websocket.Conn) (websocket.MessageType, []byte) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	typ, data, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("read frame: %v", err)
	}
	return typ, data
}

// wsTestEvent is the oracle's _event(): the full twelve-field contract.
func wsTestEvent(deviceID string) events.Event {
	return events.Event{
		EventType:         "speech_detected",
		Timestamp:         startedAt,
		DeviceID:          deviceID,
		WakewordPhrase:    ptrOf("Hey Jarvis"),
		WakewordScores:    []float64{0.91},
		SpeakerID:         ptrOf("speaker_a"),
		SpeakerConfidence: ptrOf(0.88),
		Transcription:     ptrOf("start monitoring now"),
		Metadata:          map[string]any{"source": "test"},
	}
}

func TestPingPongRawText(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	conn := dialWS(t, srv)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := conn.Write(ctx, websocket.MessageText, []byte("ping")); err != nil {
		t.Fatalf("send ping: %v", err)
	}
	typ, data, err := conn.Read(ctx)
	if err != nil {
		t.Fatalf("read pong: %v", err)
	}
	// Raw TEXT frame, exactly "pong" — not a JSON envelope.
	if typ != websocket.MessageText {
		t.Errorf("message type = %v, want text", typ)
	}
	if string(data) != "pong" {
		t.Errorf("reply = %q, want raw text pong (not JSON)", data)
	}
}

func TestPingIgnoresOtherText(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	conn := dialWS(t, srv)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	// "ping" followed by other text: only the ping gets a reply, and the
	// connection stays usable afterwards.
	for _, msg := range []string{"ping", "hello", "ping"} {
		if err := conn.Write(ctx, websocket.MessageText, []byte(msg)); err != nil {
			t.Fatalf("send %q: %v", msg, err)
		}
	}
	for _, want := range []string{"pong", "pong"} {
		_, data, err := conn.Read(ctx)
		if err != nil {
			t.Fatalf("read: %v", err)
		}
		if string(data) != want {
			t.Errorf("reply = %q, want %q", data, want)
		}
	}
}

func TestEventBroadcastPayloadShape(t *testing.T) {
	srv, _, bus := newHarness(t, Deps{})
	conn := dialWS(t, srv)
	syncHandshake(t, conn)

	bus.Publish(wsTestEvent("cam_1"))

	typ, data := readFrame(t, conn)
	if typ != websocket.MessageText {
		t.Fatalf("frame type = %v, want text", typ)
	}
	// The envelope has exactly the two keys "type" and "data".
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("frame is not JSON: %v (%q)", err, data)
	}
	if len(raw) != 2 {
		t.Fatalf("envelope keys = %d, want 2 (type, data): %q", len(raw), data)
	}
	var envelope struct {
		Type string         `json:"type"`
		Data map[string]any `json:"data"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil {
		t.Fatalf("decode envelope: %v", err)
	}
	if envelope.Type != "event" {
		t.Errorf("type = %q, want event", envelope.Type)
	}
	// The data payload is the exact twelve-key oracle contract.
	if len(envelope.Data) != 12 {
		t.Errorf("data keys = %d, want 12: %v", len(envelope.Data), envelope.Data)
	}
	want := map[string]any{
		"event_type":         "speech_detected",
		"timestamp":          startedAtISO,
		"device_id":          "cam_1",
		"wakeword_phrase":    "Hey Jarvis",
		"wakeword_scores":    []any{0.91},
		"speaker_id":         "speaker_a",
		"speaker_confidence": 0.88,
		"transcription":      "start monitoring now",
		"position_share":     nil,
		"location":           nil,
		"error":              nil,
		"metadata":           map[string]any{"source": "test"},
	}
	if !reflect.DeepEqual(envelope.Data, want) {
		t.Errorf("data = %v,\nwant %v", envelope.Data, want)
	}
}

func TestEventsDeliveredInPublishOrder(t *testing.T) {
	srv, _, bus := newHarness(t, Deps{})
	conn := dialWS(t, srv)
	syncHandshake(t, conn)

	bus.Publish(wsTestEvent("cam_first"))
	bus.Publish(wsTestEvent("cam_second"))

	for _, want := range []string{"cam_first", "cam_second"} {
		_, data := readFrame(t, conn)
		var envelope struct {
			Data map[string]any `json:"data"`
		}
		if err := json.Unmarshal(data, &envelope); err != nil {
			t.Fatalf("decode frame %q: %v", data, err)
		}
		if envelope.Data["device_id"] != want {
			t.Errorf("device_id = %v, want %v (publish order)", envelope.Data["device_id"], want)
		}
	}
}

func TestUnsubscribesOnDisconnect(t *testing.T) {
	// Goroutine-leak check: the per-connection writer goroutine and the
	// server's connection goroutines must all be gone after disconnect, and
	// publishing after disconnect must be a silent no-op (no panic).
	baseline := runtime.NumGoroutine()
	srv, _, bus := newHarness(t, Deps{})
	conn := dialWS(t, srv)
	syncHandshake(t, conn)

	// Abrupt client disconnect.
	if err := conn.CloseNow(); err != nil {
		t.Fatalf("close client conn: %v", err)
	}
	srv.Close() // idempotent; cleanup closes again harmlessly

	// Publish after disconnect: silent no-op.
	bus.Publish(wsTestEvent("cam_gone"))

	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > baseline {
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: %d goroutines, baseline %d", runtime.NumGoroutine(), baseline)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// TestHubDropsFrameWhenSendChannelFull is a white-box check of the
// never-block-the-bus guarantee: a client whose 256-frame send buffer is
// full gets the frame DROPPED (logged), and Publish returns immediately.
func TestHubDropsFrameWhenSendChannelFull(t *testing.T) {
	var logBuf bytes.Buffer
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logBuf, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })

	bus := events.NewBus()
	hub := newHub(bus)
	client := &wsClient{ch: make(chan []byte, wsSendBuffer)}
	hub.add(client)
	for range wsSendBuffer {
		client.ch <- []byte("x")
	}

	// Publish must not block and must drop the frame.
	done := make(chan struct{})
	go func() {
		bus.Publish(wsTestEvent("cam_slow"))
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Publish blocked on a full send channel")
	}
	if len(client.ch) != wsSendBuffer {
		t.Errorf("channel len = %d, want %d (frame dropped, not queued)", len(client.ch), wsSendBuffer)
	}
	if !strings.Contains(logBuf.String(), "drop") {
		t.Errorf("drop not logged; log = %q", logBuf.String())
	}

	// After removal, publishing delivers to nobody and logs nothing.
	hub.remove(client)
	logBuf.Reset()
	bus.Publish(wsTestEvent("cam_removed"))
	if logBuf.Len() != 0 {
		t.Errorf("unexpected log after remove: %q", logBuf.String())
	}
}
