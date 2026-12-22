package audio

import (
	"bytes"
	"testing"
	"time"
)

// TestFrameCreation mirrors tests/unit/test_domain_models.py::test_audio_frame_creation:
// the frame must carry all six normalized fields, readable back unchanged.
func TestFrameCreation(t *testing.T) {
	ts := time.Date(2026, 12, 11, 15, 20, 0, 0, time.Local)
	frame := Frame{
		DeviceID:   "test_device",
		Timestamp:  ts,
		PCM16:      []byte("test_audio_data"),
		SampleRate: 16000,
		Channels:   1,
		SourceKind: "udp",
	}

	if frame.DeviceID != "test_device" {
		t.Errorf("DeviceID = %q, want %q", frame.DeviceID, "test_device")
	}
	if !frame.Timestamp.Equal(ts) {
		t.Errorf("Timestamp = %v, want %v", frame.Timestamp, ts)
	}
	if !bytes.Equal(frame.PCM16, []byte("test_audio_data")) {
		t.Errorf("PCM16 = %q, want %q", frame.PCM16, "test_audio_data")
	}
	if frame.SampleRate != 16000 {
		t.Errorf("SampleRate = %d, want 16000", frame.SampleRate)
	}
	if frame.Channels != 1 {
		t.Errorf("Channels = %d, want 1", frame.Channels)
	}
	if frame.SourceKind != "udp" {
		t.Errorf("SourceKind = %q, want %q", frame.SourceKind, "udp")
	}
}
