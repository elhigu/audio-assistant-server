// Package events defines the detection-event contract shared by ingestion,
// the orchestrator, the API, and the terminal monitor.
//
// The JSON shape is the design-doc contract: exactly twelve keys, Python
// datetime.isoformat() timestamps (local, no offset, microseconds omitted
// when zero), and nullable fields that marshal as JSON null / [] / {}
// rather than being dropped.
package events

import (
	"encoding/json"
	"time"
)

// Event is a single detection or system event. Field names, order, and the
// twelve JSON keys mirror the Python oracle's domain/events.py::DetectionEvent
// and adapters/api.py::_event_to_json. Nullable fields are pointers so an
// unset value marshals as JSON null; WakewordScores and Metadata marshal as
// [] and {} respectively when empty (never null).
type Event struct {
	EventType         string         `json:"event_type"`
	Timestamp         time.Time      `json:"timestamp"`
	DeviceID          string         `json:"device_id"`
	WakewordPhrase    *string        `json:"wakeword_phrase"`
	WakewordScores    []float64      `json:"wakeword_scores"`
	SpeakerID         *string        `json:"speaker_id"`
	SpeakerConfidence *float64       `json:"speaker_confidence"`
	Transcription     *string        `json:"transcription"`
	PositionShare     *float64       `json:"position_share"`
	Location          *[3]float64    `json:"location"`
	Error             *string        `json:"error"`
	Metadata          map[string]any `json:"metadata"`
}

// MarshalJSON renders the event with the twelve-key contract. It uses the
// alias-type trick (eventJSON := Event) to shed Event's own MarshalJSON and
// avoid infinite recursion, then overlays a pre-formatted timestamp string
// at the same JSON key. The outer Timestamp (depth 0) shadows the embedded
// eventJSON.Timestamp (depth 1) during marshalling.
func (e Event) MarshalJSON() ([]byte, error) {
	type eventJSON Event

	aux := struct {
		eventJSON
		Timestamp string `json:"timestamp"`
	}{
		eventJSON: eventJSON(e),
		Timestamp: FormatISO(e.Timestamp),
	}
	// Python parity: empty scores and metadata marshal as [] and {}, never null.
	if aux.WakewordScores == nil {
		aux.WakewordScores = []float64{}
	}
	if aux.Metadata == nil {
		aux.Metadata = map[string]any{}
	}
	return json.Marshal(aux)
}
