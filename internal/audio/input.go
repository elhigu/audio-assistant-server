// This file is part of package audio; see audio.go for the package doc.
package audio

import (
	"context"
	"fmt"
)

// Input is an audio source producing normalized Frames — the Go
// counterpart of the Python oracle's
// domain/interfaces.py::AudioSource (start/stop), reshaped for Go:
// context-aware Start returning an error, a receive-only frame channel
// instead of a push callback, and Close.
//
// Contract for implementations:
//
//   - Frames() returns a non-nil receive-only channel at all times,
//     including before the first Start. Each Start replaces the channel
//     with a fresh buffered one; consumers that must survive restarts read
//     through RestartableMic, which forwards inner frames onto its own
//     stable channel.
//   - Capture ends on Close() or on an unrecoverable stream error; in
//     either case the implementation closes the current frames channel to
//     signal stream death. RestartableMic tells the two apart with its
//     own stop flag and restarts on unexpected death.
//   - Every Frame's PCM16 must be a freshly allocated slice: the
//     ingestion service retains payloads (the raw-PCM parse path aliases
//     its input), so implementations must never reuse a read buffer —
//     the same discipline as ingest.UDPServer's per-datagram copy.
//   - Close is idempotent and never fails: like the oracle's stop()
//     (and UDPServer.Stop), resource-release errors are logged, not
//     returned. Start DOES surface errors — a missing or broken device
//     must never be swallowed (approved deviation #1).
type Input interface {
	Start(ctx context.Context) error
	Frames() <-chan Frame
	Close() error
}

// Microphone identity and geometry constants, mirroring the oracle's
// adapters/microphone_input.py (DEVICE_ID = "microphone";
// MicrophoneStreamConfig defaults: sample_rate 16000, channels 1,
// blocksize 512) and the project audio invariant (PCM16LE mono
// 16000 Hz, 512-frame mic blocks).
const (
	// MicDeviceID is the device id the microphone ingests under
	// (Python: DEVICE_ID).
	MicDeviceID = "microphone"
	// MicSourceKind is the source kind tagged on microphone packets
	// (Python: process_packet(source="microphone")).
	MicSourceKind = "microphone"

	micChannels    = 1
	micBlockSize   = 512
	micSampleRate  = 16000
	micFrameBuffer = 1024
)

// validateDeviceIndex reports whether idx is a valid device index among
// count devices. The oracle raises ValueError("Invalid device index: ...")
// from start() for out-of-range indices; the Go port surfaces the failure
// as an error instead (approved deviation #1 — never swallowed).
func validateDeviceIndex(idx, count int) error {
	if idx < 0 || idx >= count {
		return fmt.Errorf("invalid device index: %d (have %d devices)", idx, count)
	}
	return nil
}
