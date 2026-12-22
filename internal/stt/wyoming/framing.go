// Framing codec for the Wyoming streaming-audio protocol.
//
// Wire format (newline-delimited, one event per frame):
//
//	{"type": T, "data": {...}, "data_length": N, "payload_length": M}\n
//	<N bytes of additional JSON, merged ON TOP of the header data>
//	<M bytes of binary payload (PCM for audio-chunk events)>
//
// Encode writes the data JSON both in the header "data" field and as the
// trailing N bytes, so a peer that reads only the header, only the trailing
// JSON, or merges them (the reference wyoming behaviour) all observe the
// same event. Decode merges the trailing JSON over the header data, matching
// the reference server's semantics.
package wyoming

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Event is one decoded wyoming framing event. Data is the merged map
// (header "data" with the trailing JSON applied on top); Payload is the
// binary payload bytes (nil when payload_length == 0). For non-audio events
// the payload is decoded but semantically ignored by the Session.
type Event struct {
	Type    string
	Data    map[string]any
	Payload []byte
}

// maxEventBytes caps one event's total wire size (header line + trailing
// data JSON + payload). A peer that sends bytes but never completes a frame
// — or claims an enormous length — must not grow the decoder's buffer
// without bound. Legitimate wyoming events (transcripts, audio-chunk
// headers) are orders of magnitude below this.
const maxEventBytes = 4 << 20 // 4 MiB

// frameHeader is the JSON line preceding every event's data+payload bytes.
type frameHeader struct {
	Type          string         `json:"type"`
	Data          map[string]any `json:"data"`
	DataLength    int            `json:"data_length"`
	PayloadLength int            `json:"payload_length"`
}

// Encode marshals one event to its wire form: header line + "\n" + N bytes
// of data JSON + M bytes of payload. An empty/nil data map emits "data":{}
// with data_length 0 (no trailing bytes); an empty/nil payload emits
// payload_length 0. The only error is a data map json.Marshal cannot encode
// (channels, funcs, NaN floats) — callers pass plain JSON-shaped maps.
func Encode(eventType string, data map[string]any, payload []byte) ([]byte, error) {
	if data == nil {
		data = map[string]any{}
	}
	var dataJSON []byte
	if len(data) > 0 {
		var err error
		dataJSON, err = json.Marshal(data)
		if err != nil {
			return nil, fmt.Errorf("wyoming: encoding %q event data: %w", eventType, err)
		}
	}
	header, err := json.Marshal(frameHeader{
		Type:          eventType,
		Data:          data,
		DataLength:    len(dataJSON),
		PayloadLength: len(payload),
	})
	if err != nil {
		// Unreachable for the fixed header shape; kept for totality.
		return nil, fmt.Errorf("wyoming: encoding %q event header: %w", eventType, err)
	}
	out := make([]byte, 0, len(header)+1+len(dataJSON)+len(payload))
	out = append(out, header...)
	out = append(out, '\n')
	out = append(out, dataJSON...)
	out = append(out, payload...)
	return out, nil
}

// Decoder incrementally decodes a wyoming byte stream into events. Feed
// appends bytes and returns every event that became complete; incomplete
// frames stay buffered until more bytes arrive. A malformed header or data
// JSON, a negative length, or an event over the maxEventBytes cap (claimed
// or un-terminated) is unrecoverable (frame boundaries cannot be
// re-established): the decoder drops its buffer and returns the error —
// callers must abandon the connection. The cap also bounds memory growth:
// a peer that sends bytes but never completes a frame cannot grow the
// buffer without limit.
type Decoder struct {
	buf []byte
}

// NewDecoder builds an empty stream decoder.
func NewDecoder() *Decoder {
	return &Decoder{}
}

// Feed appends p to the internal buffer and returns all events completed by
// it. Events keep wire order; payload bytes are copied out (the caller may
// reuse p).
func (d *Decoder) Feed(p []byte) ([]Event, error) {
	d.buf = append(d.buf, p...)
	var events []Event
	for {
		nl := bytes.IndexByte(d.buf, '\n')
		if nl < 0 {
			// A peer streaming bytes with no newline must not grow the
			// buffer without bound (maxEventBytes caps every event).
			if len(d.buf) > maxEventBytes {
				d.reset()
				return nil, fmt.Errorf("wyoming: event header exceeds the %d-byte cap without termination", maxEventBytes)
			}
			return events, nil // header not terminated yet
		}
		var hdr frameHeader
		if err := json.Unmarshal(d.buf[:nl], &hdr); err != nil {
			d.reset()
			return nil, fmt.Errorf("wyoming: malformed event header: %w", err)
		}
		if hdr.DataLength < 0 || hdr.PayloadLength < 0 {
			d.reset()
			return nil, fmt.Errorf("wyoming: negative frame lengths (data_length %d, payload_length %d)",
				hdr.DataLength, hdr.PayloadLength)
		}
		// Cap the CLAIMED lengths before waiting on them (checked per
		// length so the sum cannot overflow): a frame that would need
		// more than maxEventBytes is unrecoverable, like a malformed one.
		if hdr.DataLength > maxEventBytes || hdr.PayloadLength > maxEventBytes ||
			nl+1+hdr.DataLength+hdr.PayloadLength > maxEventBytes {
			d.reset()
			return nil, fmt.Errorf("wyoming: %q event exceeds the %d-byte cap (data_length %d, payload_length %d)",
				hdr.Type, maxEventBytes, hdr.DataLength, hdr.PayloadLength)
		}
		total := nl + 1 + hdr.DataLength + hdr.PayloadLength
		if len(d.buf) < total {
			return events, nil // frame incomplete; wait for more bytes
		}

		data := hdr.Data
		if data == nil {
			data = map[string]any{}
		}
		if hdr.DataLength > 0 {
			var extra map[string]any
			if err := json.Unmarshal(d.buf[nl+1:nl+1+hdr.DataLength], &extra); err != nil {
				d.reset()
				return nil, fmt.Errorf("wyoming: malformed %q event data: %w", hdr.Type, err)
			}
			for k, v := range extra {
				data[k] = v // trailing JSON merges on top of the header data
			}
		}
		var payload []byte
		if hdr.PayloadLength > 0 {
			payload = bytes.Clone(d.buf[nl+1+hdr.DataLength : total])
		}
		events = append(events, Event{Type: hdr.Type, Data: data, Payload: payload})
		d.buf = d.buf[total:]
	}
}

func (d *Decoder) reset() {
	d.buf = nil
}
