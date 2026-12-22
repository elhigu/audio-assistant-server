package tui

// llm_send row/detail pins (mirrors the per-type test style of the
// stt_path badge tests): the EVENTS row renders the type, device and the
// quoted transcript in the calm cyan style, the kind/mode metadata stays
// out of the row, and the DETAIL section shows kind/mode as field rows.

import (
	"strings"
	"testing"

	"github.com/muesli/termenv"

	"audioserver/internal/events"
)

func TestEventRowText_LlmSendColorAndShape(t *testing.T) {
	forceProfile(t, termenv.ANSI)
	e := events.Event{
		EventType:     "llm_send",
		Timestamp:     fixtureNow,
		DeviceID:      "dev1",
		Transcription: fs("e f g"),
		Metadata:      map[string]any{"kind": "steer", "mode": "steer"},
	}
	got := eventRowText(e)
	// The row shape: time, type, device, quoted transcript — colored with
	// the existing cyan style (the calm style, like the wakeword rows).
	plain := fixtureNow.Format("15:04:05") + ` llm_send dev1 "e f g"`
	if got != cyanStyle.Render(plain) {
		t.Errorf("eventRowText = %q, want the cyan-rendered row %q", got, cyanStyle.Render(plain))
	}
	// The kind/mode metadata never leaks into the row (only stt_path
	// badges rows) — the equality above already pins the exact shape;
	// assert the metadata values are absent as a readable second pin.
	if strings.Contains(got, "kind") || strings.Contains(got, "correction") {
		t.Errorf("eventRowText leaks llm_send metadata into the row: %q", got)
	}
}

func TestDetailLines_LlmSendKindMode(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	e := &events.Event{
		EventType:     "llm_send",
		Timestamp:     fixtureNow,
		DeviceID:      "dev1",
		Transcription: fs("a b c d"),
		Metadata:      map[string]any{"kind": "correction", "mode": "steer"},
	}
	joined := strings.Join(detailLines(e, 75, nil), "\n")
	if !strings.Contains(joined, "kind: correction") {
		t.Errorf("detail missing the kind field row in:\n%s", joined)
	}
	if !strings.Contains(joined, "mode: steer") {
		t.Errorf("detail missing the mode field row in:\n%s", joined)
	}
	// Non-string or empty values render no row at all.
	e.Metadata = map[string]any{"kind": 42.0, "mode": ""}
	joined = strings.Join(detailLines(e, 75, nil), "\n")
	if strings.Contains(joined, "kind:") || strings.Contains(joined, "mode:") {
		t.Errorf("detail renders kind/mode for non-string or empty values:\n%s", joined)
	}
}
