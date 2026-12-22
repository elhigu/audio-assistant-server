//go:build !portaudio || !cgo

// This file is part of package server; see server.go for the package doc.
//
// Build guard: the counterpart of mic_portaudio.go for untagged (or
// cgo-less) builds — the default for the test gate, which must never
// execute real PortAudio. The stub errors, and Start degrades per the
// approved deviation (ERROR log naming the remedy, microphone recorded
// ingress-down in the store, server keeps running).

package server

import (
	"fmt"

	"audioserver/internal/audio"
)

func newPortAudioMic(deviceIndex *int, sampleRate int) (audio.Input, error) {
	return nil, fmt.Errorf("microphone input requires a portaudio-enabled build (rebuild with -tags portaudio and cgo)")
}
