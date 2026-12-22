// This file is part of package ingest; see parse.go for the package doc.
package ingest

import (
	"context"

	"audioserver/internal/audio"
)

// Pump reads frames from an audio.Input and feeds them to the ingestion
// service as microphone packets — the Go counterpart of the Python
// oracle's push path (adapters/microphone_input.py::_audio_callback →
// ingestion.process_packet(pcm, source="microphone", device_id="microphone")).
// The pump lives in package ingest (not audio) because audio must not
// import ingest; ingest already imports audio for Frame.
//
// Blocks until ctx is cancelled or the input's frames channel closes
// (stream death with no RestartableMic wrapper in front). Each frame's
// PCM16 is passed through as-is: Input implementations must hand out
// freshly allocated payloads per frame (see the audio.Input contract),
// because the service's raw-PCM parse path aliases its input.
func Pump(ctx context.Context, in audio.Input, svc *Service, deviceID string) {
	frames := in.Frames()
	for {
		select {
		case f, ok := <-frames:
			if !ok {
				return
			}
			svc.ProcessPacket(f.PCM16, audio.MicSourceKind, deviceID)
		case <-ctx.Done():
			return
		}
	}
}
