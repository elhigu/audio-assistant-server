//go:build !portaudio || !cgo

// Untagged stub of the portaudio LocalSpeaker (the real file is
// speaker_portaudio.go, mirroring internal/server/mic_stub.go's pattern):
// default builds, tests, and the gate never link cgo/PortAudio, and
// NewLocalSpeaker explains how to get the real one.
package playback

import "errors"

// ErrNoPortAudio is returned by NewLocalSpeaker in untagged builds.
var ErrNoPortAudio = errors.New("playback: local speaker requires the portaudio build (-tags portaudio with cgo; the dev shell sets GOFLAGS)")

// NewLocalSpeaker is the untagged stub factory: it always errors.
func NewLocalSpeaker() (Speaker, error) {
	return nil, ErrNoPortAudio
}
