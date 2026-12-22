// Package vad provides voice activity detection (VAD) for the audio server.
//
// The Silero implementation (silero.go) wraps an ONNX Runtime session over
// models/vad/silero_vad.onnx, staged by scripts/fetch_models.sh. Audio is
// PCM16LE mono at 16 kHz; each Process call consumes exactly 512 samples
// (32 ms) and returns the probability that the chunk contains speech.
//
// Callers resolve endpointing.vad_model_path themselves; the empty-string
// default ("models/vad/silero_vad.onnx") is applied at the call site, not
// here.
package vad

// VAD is a stateful voice activity detector. Implementations carry hidden
// state across Process calls; Reset clears that state.
type VAD interface {
	// Reset clears the detector's internal (hidden) state so subsequent
	// Process calls behave as if the detector had just been created.
	Reset()

	// Process consumes exactly 512 samples of PCM16LE mono 16 kHz audio and
	// returns the probability in [0, 1] that the chunk contains speech.
	// It returns an error for any other chunk length.
	Process(chunk []int16) (float32, error)

	// Close releases all native resources held by the detector. The
	// detector must not be used afterwards.
	Close() error
}
