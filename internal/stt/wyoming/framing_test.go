package wyoming

// Wyoming framing codec tests: the wire format is
//
//	{"type": T, "data": {...}, "data_length": N, "payload_length": M}\n
//	<N bytes of additional JSON, merged on top of the header data>
//	<M bytes of binary payload>
//
// The codec is exercised hard: round-trips, events split across Feed calls
// (byte-by-byte and mid-frame), multiple events per Feed, binary payloads
// containing '\n' (the delimiter must never confuse the length-driven parse),
// header/trailing data merge semantics, and malformed-frame errors.

import (
	"bytes"
	"math/rand"
	"reflect"
	"strings"
	"testing"
)

func TestEncode_RoundTrip_DataAndPayload(t *testing.T) {
	data := map[string]any{"rate": 16000, "width": 2, "channels": 1}
	payload := []byte{0x01, 0x02, 0x03, 0xff, 0x00}

	wire, err := Encode("audio-chunk", data, payload)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}

	events, err := NewDecoder().Feed(wire)
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("decoded %d events, want 1", len(events))
	}
	got := events[0]
	if got.Type != "audio-chunk" {
		t.Errorf("Type = %q, want %q", got.Type, "audio-chunk")
	}
	for _, k := range []string{"rate", "width", "channels"} {
		v, ok := got.Data[k]
		if !ok {
			t.Errorf("merged data missing key %q (data %+v)", k, got.Data)
			continue
		}
		// JSON numbers decode as float64.
		if f, ok := v.(float64); !ok || !reflect.DeepEqual(f, float64(data[k].(int))) {
			t.Errorf("data[%q] = %v (%T), want %v", k, v, v, data[k])
		}
	}
	if !bytes.Equal(got.Payload, payload) {
		t.Errorf("Payload = %x, want %x", got.Payload, payload)
	}
}

func TestEncode_RoundTrip_NoDataNoPayload(t *testing.T) {
	// audio-stop: header only, zero lengths.
	wire, err := Encode("audio-stop", nil, nil)
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if !bytes.HasSuffix(wire, []byte("\n")) {
		t.Errorf("wire %q does not end with the header newline", wire)
	}
	// Nothing may follow the newline for a zero-length frame.
	line := wire[:len(wire)-1]
	if !strings.Contains(string(line), `"data_length":0`) || !strings.Contains(string(line), `"payload_length":0`) {
		t.Errorf("header %q lacks zero lengths", line)
	}

	events, err := NewDecoder().Feed(wire)
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 1 || events[0].Type != "audio-stop" {
		t.Fatalf("decoded %+v, want one audio-stop event", events)
	}
	if len(events[0].Payload) != 0 {
		t.Errorf("Payload = %x, want empty", events[0].Payload)
	}
	if events[0].Data == nil || len(events[0].Data) != 0 {
		t.Errorf("Data = %v, want empty map (non-nil)", events[0].Data)
	}
}

func TestDecode_MultipleEventsPerFeed(t *testing.T) {
	var wire []byte
	a, _ := Encode("transcribe", map[string]any{"language": "fi"}, nil)
	b, _ := Encode("audio-start", map[string]any{"rate": 16000}, nil)
	c, _ := Encode("audio-chunk", nil, []byte{9, 8, 7})
	wire = append(wire, a...)
	wire = append(wire, b...)
	wire = append(wire, c...)

	events, err := NewDecoder().Feed(wire)
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 3 {
		t.Fatalf("decoded %d events, want 3", len(events))
	}
	wantTypes := []string{"transcribe", "audio-start", "audio-chunk"}
	for i, want := range wantTypes {
		if events[i].Type != want {
			t.Errorf("event %d Type = %q, want %q", i, events[i].Type, want)
		}
	}
	if !bytes.Equal(events[2].Payload, []byte{9, 8, 7}) {
		t.Errorf("third payload = %x, want [9 8 7]", events[2].Payload)
	}
}

func TestDecode_SplitAcrossFeeds_ByteByByte(t *testing.T) {
	payload := bytes.Repeat([]byte{0xAB}, 1024)
	wire, _ := Encode("audio-chunk", map[string]any{"rate": 16000, "width": 2, "channels": 1}, payload)

	dec := NewDecoder()
	var got []Event
	for i := 0; i < len(wire); i++ {
		events, err := dec.Feed(wire[i : i+1])
		if err != nil {
			t.Fatalf("Feed byte %d: %v", i, err)
		}
		got = append(got, events...)
	}
	if len(got) != 1 {
		t.Fatalf("decoded %d events from byte-by-byte feed, want 1", len(got))
	}
	if got[0].Type != "audio-chunk" || !bytes.Equal(got[0].Payload, payload) {
		t.Errorf("decoded event mismatch: type %q payload %d bytes", got[0].Type, len(got[0].Payload))
	}
}

func TestDecode_RandomSplits(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	wire, _ := Encode("audio-chunk", map[string]any{"rate": 16000}, bytes.Repeat([]byte{7}, 500))
	wire = append(wire, mustEncode(t, "transcript", map[string]any{"text": "hello"}, nil)...)
	wire = append(wire, mustEncode(t, "info", nil, nil)...)

	dec := NewDecoder()
	var got []Event
	for len(wire) > 0 {
		n := 1 + rng.Intn(7)
		if n > len(wire) {
			n = len(wire)
		}
		events, err := dec.Feed(wire[:n])
		if err != nil {
			t.Fatalf("Feed(%d bytes): %v", n, err)
		}
		got = append(got, events...)
		wire = wire[n:]
	}
	if len(got) != 3 {
		t.Fatalf("decoded %d events, want 3", len(got))
	}
	if got[1].Type != "transcript" {
		t.Errorf("second event Type = %q, want transcript", got[1].Type)
	}
	if text, _ := got[1].Data["text"].(string); text != "hello" {
		t.Errorf("transcript text = %v, want %q", got[1].Data["text"], "hello")
	}
}

func TestDecode_PayloadWithNewlineBytes(t *testing.T) {
	// PCM payload containing '\n' (0x0A) bytes: the header line ends at the
	// FIRST newline, and everything after it is length-driven — the payload
	// must survive verbatim.
	payload := []byte{0x0A, 0x0D, '\n', 'x', 0x0A, 0x0A}
	wire, _ := Encode("audio-chunk", nil, payload)
	events, err := NewDecoder().Feed(wire)
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 1 || !bytes.Equal(events[0].Payload, payload) {
		t.Fatalf("payload round-trip failed: %+v", events)
	}
}

func TestDecode_TrailingDataMergesOnTopOfHeader(t *testing.T) {
	// Hand-built frame: header data {"text":"hel","keep":1} + trailing
	// {"text":"lo!"} merges ON TOP of the header data.
	trailing := []byte(`{"text":"lo!"}`)
	header := []byte(`{"type":"transcript","data":{"text":"hel","keep":1},` +
		`"data_length":` + itoa(len(trailing)) + `,"payload_length":0}`)
	wire := append(append(header, '\n'), trailing...)

	events, err := NewDecoder().Feed(wire)
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("decoded %d events, want 1", len(events))
	}
	if got := events[0].Data["text"]; got != "lo!" {
		t.Errorf("merged text = %v, want %q (trailing must win)", got, "lo!")
	}
	if got := events[0].Data["keep"]; got != float64(1) {
		t.Errorf("merged keep = %v, want 1 (header key preserved)", got)
	}
}

func TestDecode_SplitMidFrame_NoEventUntilComplete(t *testing.T) {
	payload := bytes.Repeat([]byte{5}, 2048)
	wire, _ := Encode("audio-chunk", map[string]any{"rate": 16000}, payload)

	dec := NewDecoder()
	// Feed everything except the last payload byte: no event may surface.
	events, err := dec.Feed(wire[:len(wire)-1])
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 0 {
		t.Fatalf("incomplete frame produced %d events, want 0", len(events))
	}
	// The final byte completes it.
	events, err = dec.Feed(wire[len(wire)-1:])
	if err != nil {
		t.Fatalf("Feed: %v", err)
	}
	if len(events) != 1 || !bytes.Equal(events[0].Payload, payload) {
		t.Fatalf("completed frame mismatch: %+v", events)
	}
}

func TestDecode_MalformedHeader_Errors(t *testing.T) {
	cases := []struct {
		name string
		wire []byte
	}{
		{"not json", []byte("garbage\n{}")},
		{"negative data_length", []byte("{\"type\":\"x\",\"data\":{},\"data_length\":-1,\"payload_length\":0}\n")},
		{"negative payload_length", []byte("{\"type\":\"x\",\"data\":{},\"data_length\":0,\"payload_length\":-5}\n")},
		{"trailing data not json", append([]byte("{\"type\":\"x\",\"data\":{},\"data_length\":4,\"payload_length\":0}\n"), []byte("!!!!")...)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := NewDecoder().Feed(tc.wire)
			if err == nil {
				t.Fatal("Feed accepted a malformed frame; want error")
			}
		})
	}
}

// TestDecode_OversizedFrame_Rejects caps memory growth: a peer that sends
// bytes but never completes a frame — or claims an enormous length — must
// not grow the decoder's buffer without bound. Every event is capped at
// maxEventBytes; over the cap the decoder errors and resets (the caller
// abandons the connection), and a legal just-under-cap event still decodes.
func TestDecode_OversizedFrame_Rejects(t *testing.T) {
	hdr := func(dataLen, payloadLen int) []byte {
		return []byte(`{"type":"transcript","data":{},"data_length":` + itoa(dataLen) +
			`,"payload_length":` + itoa(payloadLen) + "}\n")
	}

	t.Run("declared data_length over cap", func(t *testing.T) {
		dec := NewDecoder()
		_, err := dec.Feed(hdr(maxEventBytes+1, 0))
		if err == nil {
			t.Fatal("Feed accepted a frame declaring data_length over the cap; want error")
		}
		// The decoder resets: a subsequent valid frame decodes cleanly.
		evs, err := dec.Feed(mustEncode(t, "transcript", map[string]any{"text": "hi"}, nil))
		if err != nil || len(evs) != 1 {
			t.Fatalf("post-reset Feed = (%v, %v), want one clean event", evs, err)
		}
	})

	t.Run("declared payload_length over cap", func(t *testing.T) {
		dec := NewDecoder()
		_, err := dec.Feed(hdr(0, maxEventBytes+1))
		if err == nil {
			t.Fatal("Feed accepted a frame declaring payload_length over the cap; want error")
		}
	})

	t.Run("unterminated header over cap", func(t *testing.T) {
		// A peer streaming bytes with no newline must not grow the buffer
		// past the cap.
		dec := NewDecoder()
		_, err := dec.Feed(bytes.Repeat([]byte("x"), maxEventBytes+1))
		if err == nil {
			t.Fatal("Feed accepted an unterminated header over the cap; want error")
		}
	})

	t.Run("large but legal event decodes", func(t *testing.T) {
		payload := bytes.Repeat([]byte{7}, maxEventBytes-4096)
		evs, err := NewDecoder().Feed(mustEncode(t, "audio-chunk", nil, payload))
		if err != nil {
			t.Fatalf("Feed of a just-under-cap event: %v", err)
		}
		if len(evs) != 1 || !bytes.Equal(evs[0].Payload, payload) {
			t.Fatalf("just-under-cap event mismatch: %d events", len(evs))
		}
	})
}

func mustEncode(t *testing.T, typ string, data map[string]any, payload []byte) []byte {
	t.Helper()
	wire, err := Encode(typ, data, payload)
	if err != nil {
		t.Fatalf("Encode(%s): %v", typ, err)
	}
	return wire
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var b [8]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	return string(b[i:])
}
