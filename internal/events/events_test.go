package events

import (
	"encoding/json"
	"reflect"
	"testing"
	"time"
)

func ptr[T any](v T) *T { return &v }

// localTime is a fixed local-zone time so FormatISO expectations are
// machine-independent wall-clock values (never UTC-constructed, per the
// task brief: Python's oracle datetimes are naive LOCAL).
func localTime(y int, mo time.Month, d, h, mi, s, ns int) time.Time {
	return time.Date(y, mo, d, h, mi, s, ns, time.Local)
}

// TestFormatISO mirrors Python datetime.isoformat() on naive local
// datetimes: "2006-01-02T15:04:05" plus ".%06d" microseconds ONLY when
// non-zero, and never a UTC offset.
func TestFormatISO(t *testing.T) {
	cases := []struct {
		name string
		in   time.Time
		want string
	}{
		{
			name: "microseconds present",
			in:   localTime(2026, time.December, 11, 15, 20, 0, 123456000),
			want: "2026-12-11T15:20:00.123456",
		},
		{
			name: "zero microseconds omitted",
			in:   localTime(2026, time.December, 11, 15, 20, 0, 0),
			want: "2026-12-11T15:20:00",
		},
		{
			name: "single microsecond zero-padded to six digits",
			in:   localTime(2026, time.December, 11, 15, 20, 0, 1000),
			want: "2026-12-11T15:20:00.000001",
		},
		{
			name: "sub-microsecond precision truncated (Python microsecond resolution)",
			in:   localTime(2026, time.December, 11, 15, 20, 0, 123456789),
			want: "2026-12-11T15:20:00.123456",
		},
		{
			name: "no offset emitted even for an explicit non-local zone",
			in:   time.Date(2026, time.December, 11, 15, 20, 0, 0, time.FixedZone("", 7200)),
			want: "2026-12-11T15:20:00",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := FormatISO(tc.in); got != tc.want {
				t.Errorf("FormatISO(%v) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func fullyPopulatedEvent() Event {
	return Event{
		EventType:         "wakeword_detected",
		Timestamp:         localTime(2026, time.December, 11, 15, 20, 0, 123456000),
		DeviceID:          "test_device",
		WakewordPhrase:    ptr("Hey Jarvis"),
		WakewordScores:    []float64{0.8, 0.9},
		SpeakerID:         ptr("speaker_a"),
		SpeakerConfidence: ptr(0.75),
		Transcription:     ptr("Hello world"),
		PositionShare:     ptr(0.25),
		Location:          &[3]float64{1.0, 2.0, 3.0},
		Error:             ptr("detection processing failed for d1: boom"),
		Metadata:          map[string]any{"source": "test"},
	}
}

var wantJSONKeys = []string{
	"event_type", "timestamp", "device_id", "wakeword_phrase",
	"wakeword_scores", "speaker_id", "speaker_confidence", "transcription",
	"position_share", "location", "error", "metadata",
}

// TestEventJSONExactKeySet mirrors the Python _event_to_json contract:
// exactly the 12 design-doc keys, no more and no fewer.
func TestEventJSONExactKeySet(t *testing.T) {
	data, err := json.Marshal(fullyPopulatedEvent())
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if len(got) != len(wantJSONKeys) {
		t.Errorf("key count = %d, want %d (got %v)", len(got), len(wantJSONKeys), got)
	}
	for _, k := range wantJSONKeys {
		if _, ok := got[k]; !ok {
			t.Errorf("missing JSON key %q", k)
		}
	}
}

// TestEventJSONValues pins the marshalled shape of a fully populated event:
// ISO timestamp string, nullable fields as values, scores/location as
// arrays, metadata as an object.
func TestEventJSONValues(t *testing.T) {
	data, err := json.Marshal(fullyPopulatedEvent())
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}

	wantScalar := map[string]any{
		"event_type":         "wakeword_detected",
		"timestamp":          "2026-12-11T15:20:00.123456",
		"device_id":          "test_device",
		"wakeword_phrase":    "Hey Jarvis",
		"speaker_id":         "speaker_a",
		"speaker_confidence": 0.75,
		"transcription":      "Hello world",
		"position_share":     0.25,
		"error":              "detection processing failed for d1: boom",
	}
	for k, want := range wantScalar {
		if !reflect.DeepEqual(got[k], want) {
			t.Errorf("key %q = %#v, want %#v", k, got[k], want)
		}
	}
	wantScores := []any{0.8, 0.9}
	if !reflect.DeepEqual(got["wakeword_scores"], wantScores) {
		t.Errorf("wakeword_scores = %#v, want %#v", got["wakeword_scores"], wantScores)
	}
	wantLocation := []any{1.0, 2.0, 3.0}
	if !reflect.DeepEqual(got["location"], wantLocation) {
		t.Errorf("location = %#v, want %#v", got["location"], wantLocation)
	}
	wantMeta := map[string]any{"source": "test"}
	if !reflect.DeepEqual(got["metadata"], wantMeta) {
		t.Errorf("metadata = %#v, want %#v", got["metadata"], wantMeta)
	}
}

// TestEventJSONDefaults mirrors tests/unit/test_domain_models.py::
// test_optional_fields_default_to_none_or_empty: unset nullable fields are
// JSON null, empty scores marshal as [] (never null), nil metadata marshals
// as {} (never null), and a zero-microsecond timestamp has no fraction.
func TestEventJSONDefaults(t *testing.T) {
	e := Event{
		EventType: "speech_detected",
		Timestamp: localTime(2026, time.December, 11, 15, 20, 0, 0),
		DeviceID:  "d1",
	}
	data, err := json.Marshal(e)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}

	if len(got) != len(wantJSONKeys) {
		t.Errorf("key count = %d, want %d", len(got), len(wantJSONKeys))
	}
	if got["timestamp"] != "2026-12-11T15:20:00" {
		t.Errorf("timestamp = %#v, want %q (no fraction for zero microseconds)", got["timestamp"], "2026-12-11T15:20:00")
	}
	for _, k := range []string{
		"wakeword_phrase", "speaker_id", "speaker_confidence",
		"transcription", "position_share", "location", "error",
	} {
		if v, ok := got[k]; !ok || v != nil {
			t.Errorf("key %q = %#v (present=%v), want JSON null", k, v, ok)
		}
	}
	scores, ok := got["wakeword_scores"].([]any)
	if !ok || len(scores) != 0 {
		t.Errorf("wakeword_scores = %#v (ok=%v), want empty array [] not null", got["wakeword_scores"], ok)
	}
	meta, ok := got["metadata"].(map[string]any)
	if !ok || len(meta) != 0 {
		t.Errorf("metadata = %#v (ok=%v), want empty object {} not null", got["metadata"], ok)
	}
}
