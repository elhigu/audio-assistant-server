package tui

// Tests for the speak-back TUI surface: the LLM panel's " speak: on|off"
// line (Options.SpeakOn, the tts.enabled state) and the tts_spoken /
// tts_skipped event rows.

import (
	"strings"
	"testing"
	"time"

	"audioserver/internal/events"

	"github.com/muesli/termenv"
)

func TestView_SpeakLine(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	v := plainModel(t, 80, 24, func(o *Options) { o.SpeakOn = true }).View()
	if !strings.Contains(v, "speak: on") {
		t.Errorf("LLM panel missing %q in:\n%s", "speak: on", v)
	}
	v = plainModel(t, 80, 24, func(o *Options) { o.SpeakOn = false }).View()
	if !strings.Contains(v, "speak: off") {
		t.Errorf("LLM panel missing %q in:\n%s", "speak: off", v)
	}
}

func TestEventRows_TTSSpokenAndSkipped(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	text := "the lights are on"
	reason := "no-say-block"
	eSpoken := events.Event{EventType: "tts_spoken", Timestamp: time.Now(), DeviceID: "mic-1", Transcription: &text}
	eSkipped := events.Event{EventType: "tts_skipped", Timestamp: time.Now(), DeviceID: "mic-1", Metadata: map[string]any{"reason": reason}}
	line := eventRowText(eSpoken)
	if !strings.Contains(line, "tts_spoken") || !strings.Contains(line, "the lights are on") {
		t.Errorf("tts_spoken row = %q", line)
	}
	line = eventRowText(eSkipped)
	if !strings.Contains(line, "tts_skipped") {
		t.Errorf("tts_skipped row = %q", line)
	}
	// The DETAIL section carries the skip reason and device label.
	label := "Kitchen sat"
	eFull := events.Event{EventType: "tts_skipped", Timestamp: time.Now(), DeviceID: "mic-1",
		Metadata: map[string]any{"reason": reason, "device_label": label}}
	details := strings.Join(detailLines(&eFull, 80, nil), "\n")
	if !strings.Contains(details, "reason: no-say-block") || !strings.Contains(details, "device label: Kitchen sat") {
		t.Errorf("detail lines missing speak-back fields in:\n%s", details)
	}
}
