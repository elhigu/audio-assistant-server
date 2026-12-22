package api

// WebSocket event stream (/ws/events), the Go port of the oracle's
// adapters/api.py ws_events route: accept, broadcast DetectionEvents as
// {"type": "event", "data": <Event>} JSON text frames, answer the raw text
// "ping" with the raw text "pong", and stop delivering to a client once it
// disconnects.
//
// Design note — why a hub instead of per-connection bus subscriptions: the
// oracle subscribes one handler per connection, but the Go Bus dedupes
// subscribers by code pointer (reflect.Value.Pointer), and Go cannot mint
// distinct function values at runtime — two closures from one func literal,
// method values across receivers, and reflect.MakeFunc results all share
// the code pointer (verified empirically). A per-connection Subscribe would
// therefore conflate every client into the first connection's handler. The
// hub instead subscribes ONE broadcast handler per router (assumption: one
// router per bus, which is what the Task 14 wiring does) and fans events out
// through per-connection send channels. Removing a client from the hub on
// disconnect is the observable equivalent of the oracle's unsubscribe:
// publishing afterwards is a silent no-op for that client, and its writer
// goroutine exits (no leak).

import (
	"encoding/json"
	"log/slog"
	"net/http"
	"sync"

	"github.com/coder/websocket"

	"audioserver/internal/events"
)

// wsSendBuffer is the per-connection send-channel capacity. The bus handler
// never blocks: a full channel means a slow client — the frame is dropped
// and logged (bounded memory; the oracle's single-threaded event loop cannot
// drop, this is the concurrent Go equivalent).
const wsSendBuffer = 256

// wsEventFrame is the wire envelope, exactly {"type":"event","data":<Event>}.
// Marshalling Data through events.Event applies the twelve-key contract and
// the FormatISO timestamp.
type wsEventFrame struct {
	Type string       `json:"type"`
	Data events.Event `json:"data"`
}

// wsClient is one connected WebSocket client: the buffered send channel
// drained by the per-connection writer goroutine. The connection itself is
// held by serve's closure, not the hub — the hub only ever queues frames.
type wsClient struct {
	ch chan []byte
}

// wsHub fans bus events out to every connected client.
type wsHub struct {
	mu      sync.Mutex
	clients map[*wsClient]struct{}
}

// newHub returns a hub subscribed to the bus with its single broadcast
// handler.
func newHub(bus *events.Bus) *wsHub {
	h := &wsHub{clients: make(map[*wsClient]struct{})}
	bus.Subscribe(h.broadcast)
	return h
}

// broadcast fans one event out to every connected client's send channel. It
// runs on the publishing goroutine and never blocks: a full channel drops
// the frame (logged) instead.
func (h *wsHub) broadcast(e events.Event) {
	payload, err := json.Marshal(wsEventFrame{Type: "event", Data: e})
	if err != nil {
		slog.Error("websocket event encode failed",
			"event_type", e.EventType, "error", err)
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	for c := range h.clients {
		select {
		case c.ch <- payload:
		default:
			slog.Warn("websocket send channel full; dropping event frame",
				"event_type", e.EventType, "device_id", e.DeviceID)
		}
	}
}

func (h *wsHub) add(c *wsClient) {
	h.mu.Lock()
	h.clients[c] = struct{}{}
	h.mu.Unlock()
}

func (h *wsHub) remove(c *wsClient) {
	h.mu.Lock()
	delete(h.clients, c)
	h.mu.Unlock()
}

// serve handles one WebSocket connection: accept, register with the hub,
// pump the "ping" → "pong" raw-text handshake (all other messages ignored),
// and tear everything down on disconnect.
func (h *wsHub) serve(w http.ResponseWriter, r *http.Request) {
	conn, err := websocket.Accept(w, r, nil)
	if err != nil {
		// Accept already wrote the HTTP error response (non-GET, missing
		// upgrade headers, ...).
		slog.Debug("websocket accept failed", "error", err)
		return
	}
	ctx := r.Context()

	client := &wsClient{ch: make(chan []byte, wsSendBuffer)}
	h.add(client)

	// The writer goroutine is the connection's ONLY writer for event frames
	// (single channel → FIFO order preserved); the read loop writes "pong"
	// directly, which coder/websocket permits (all methods are safe for
	// concurrent use except Reader/Read).
	writerDone := make(chan struct{})
	go func() {
		defer close(writerDone)
		for frame := range client.ch {
			if werr := conn.Write(ctx, websocket.MessageText, frame); werr != nil {
				return // connection dead; the read loop tears down
			}
		}
	}()

	defer func() {
		// Teardown order matters:
		//  1. remove under the hub mutex — broadcast can no longer reach
		//     the channel (publish-after-disconnect becomes a no-op);
		//  2. close the channel — safe now that no sender remains, and it
		//     lets the writer drain and exit;
		//  3. CloseNow — unblocks any in-flight Write so the writer cannot
		//     hang against a dead connection;
		//  4. wait for the writer goroutine — no leak.
		h.remove(client)
		close(client.ch)
		_ = conn.CloseNow()
		<-writerDone
	}()

	// Read loop: exactly the text "ping" answers with the raw text "pong";
	// every other message (including binary) is ignored — oracle parity.
	for {
		typ, data, rerr := conn.Read(ctx)
		if rerr != nil {
			return // client disconnected (or read failed)
		}
		if typ == websocket.MessageText && string(data) == "ping" {
			if werr := conn.Write(ctx, websocket.MessageText, []byte("pong")); werr != nil {
				return
			}
		}
	}
}
