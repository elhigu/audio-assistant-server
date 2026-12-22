package voiceid

// ONNX embedder (Task 10 stretch): the production Embedder backed by the
// resemblyzer export produced by scripts/export_speaker_model.py.
//
// The model wraps the oracle's embed_utterance path:
//   - input  "waveform"  [1, 128000] float32 — PCM16 samples / 32768,
//     truncated or tiled (looped) to the pinned 8 s @ 16 kHz width
//     (tiling rationale: the Embed doc comment and the Task 10 report);
//   - output "embedding" [1, 256] float32 — L2-normalized speaker vector.
//
// The session is created lazily on the first Embed call (CPU). The process-
// global onnxruntime environment is owned by internal/ortenv (final-review
// I2): a single shared sync.Once replaces this package's former private
// guard, which raced across packages — onnxruntime_go permits exactly one
// InitializeEnvironment per process, and a concurrent first-init loser
// stayed in error state forever. ortenv treats a foreign pre-initialized
// environment as success and never destroys the environment.

import (
	"encoding/binary"
	"fmt"
	"sync"

	ort "github.com/yalue/onnxruntime_go"

	"audioserver/internal/ortenv"
)

const (
	// speakerInputSamples is the pinned 8 s @ 16 kHz input width.
	speakerInputSamples = 128000
	// speakerEmbeddingSize is the resemblyzer embedding width.
	speakerEmbeddingSize = 256

	speakerModelInputName  = "waveform"
	speakerModelOutputName = "embedding"
)

// ONNXEmbedder implements Embedder against a resemblyzer ONNX export.
// It is safe for concurrent use: the session is created once behind a mutex
// and each Embed call allocates its own tensors (ORT session Run itself is
// thread-safe).
type ONNXEmbedder struct {
	modelPath string

	mu      sync.Mutex
	session *ort.DynamicSession[float32, float32]
}

// NewONNXEmbedder builds a lazily-initialized embedder for the model at
// modelPath. Nothing is loaded until the first Embed call.
func NewONNXEmbedder(modelPath string) *ONNXEmbedder {
	return &ONNXEmbedder{modelPath: modelPath}
}

// EmbedFunc returns e.Embed as an Embedder (the seam injected into New).
func (e *ONNXEmbedder) EmbedFunc() Embedder { return e.Embed }

// ensureSession lazily creates the CPU session (environment included).
func (e *ONNXEmbedder) ensureSession() (*ort.DynamicSession[float32, float32], error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.session != nil {
		return e.session, nil
	}
	if err := ortenv.Ensure(); err != nil {
		return nil, fmt.Errorf("voice id: onnxruntime environment: %w", err)
	}
	session, err := ort.NewDynamicSession[float32, float32](
		e.modelPath,
		[]string{speakerModelInputName},
		[]string{speakerModelOutputName},
	)
	if err != nil {
		return nil, fmt.Errorf("voice id: create session %s: %w", e.modelPath, err)
	}
	e.session = session
	return session, nil
}

// Embed converts PCM16LE audio to a 256-dim L2-normalized speaker
// embedding at the pinned 128000-sample (8 s) input width: longer clips are
// truncated, shorter clips are tiled (looped) to fill the width.
//
// The padding policy is deliberate. The brief pins a FIXED 8 s input while
// the oracle embeds at native length, and the setup matters: measured on the
// benchmark fixtures, zero-padding EVERY clip to the fixed width — the only
// zero-pad configuration this fixed-width export can produce — destroys
// discriminability (unknown holdouts score 0.92/0.94 against speaker_b's
// enrollment mean, false-accepting at the 0.80 threshold, and no accept
// threshold separates the classes: correct min 0.907 < wrong max 0.945).
// Zero-padding only the probe while enrolling at native length is not
// producible by a fixed-width model, and it fails the holdout gate anyway
// (0.665 < 0.80). Tiling (looping short clips to fill the width) preserves
// the utterance's spectral statistics, passes every fixture gate, and scores
// within ~0.03 of the native-length oracle. See the Task 10 report's
// escalation note for the setup-labeled tables and the follow-up
// recommendation (a native-length / dynamic-N export).
//
// An empty payload (or one without a complete int16 sample) fails with
// "cannot embed an empty audio sample" (mirroring the oracle embedder's
// ValueError).
func (e *ONNXEmbedder) Embed(pcm []byte) ([]float32, error) {
	if len(pcm) < 2 {
		return nil, errEmptySample
	}
	session, err := e.ensureSession()
	if err != nil {
		return nil, err
	}

	n := len(pcm) / 2 // complete int16 samples
	input := make([]float32, speakerInputSamples)
	for i := range input {
		s := i
		if n < speakerInputSamples {
			s = i % n // tile short clips to fill the pinned width
		}
		sample := int16(binary.LittleEndian.Uint16(pcm[2*s:]))
		input[i] = float32(sample) / 32768.0
	}

	inShape := ort.NewShape(1, speakerInputSamples)
	outShape := ort.NewShape(1, speakerEmbeddingSize)
	inTensor, err := ort.NewTensor[float32](inShape, input)
	if err != nil {
		return nil, fmt.Errorf("voice id: input tensor: %w", err)
	}
	defer inTensor.Destroy()
	outTensor, err := ort.NewEmptyTensor[float32](outShape)
	if err != nil {
		return nil, fmt.Errorf("voice id: output tensor: %w", err)
	}
	defer outTensor.Destroy()

	if err := session.Run(
		[]*ort.Tensor[float32]{inTensor},
		[]*ort.Tensor[float32]{outTensor},
	); err != nil {
		return nil, fmt.Errorf("voice id: run embedding session: %w", err)
	}

	embedding := make([]float32, outShape.FlattenedSize())
	copy(embedding, outTensor.GetData())
	return embedding, nil
}

// Close releases the ONNX session. The process-global onnxruntime
// environment (internal/ortenv) is intentionally never destroyed — it is
// shared with internal/wakeword and internal/vad.
func (e *ONNXEmbedder) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.session == nil {
		return nil
	}
	err := e.session.Destroy()
	e.session = nil
	return err
}
