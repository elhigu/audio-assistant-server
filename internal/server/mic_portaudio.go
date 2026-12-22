//go:build portaudio && cgo

// This file is part of package server; see server.go for the package doc.
//
// Build guard: the real microphone factory, compiled only when the
// portaudio tag AND cgo are enabled (the same guard as internal/audio's
// cgo surface). The binary links PortAudio; on hosts where the linked
// libraries do not execute (glibc mismatch), NewPortAudioMic returns an
// error and Start degrades per the approved deviation — never fatal.

package server

import "audioserver/internal/audio"

func newPortAudioMic(deviceIndex *int, sampleRate int) (audio.Input, error) {
	return audio.NewPortAudioMic(deviceIndex, sampleRate)
}
