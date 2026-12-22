// Package audio holds the normalized audio frame shared by every input
// source. Sources (UDP, microphone) and downstream consumers (wakeword,
// endpointing, capture) speak only in Frames.
package audio

import "time"

// Frame is a normalized audio frame, mirroring the Python oracle's
// domain/models.py::AudioFrame (field order and meaning; pcm16_bytes is
// named PCM16 to follow Go initialism conventions).
type Frame struct {
	DeviceID   string
	Timestamp  time.Time
	PCM16      []byte
	SampleRate int
	Channels   int
	SourceKind string
}
