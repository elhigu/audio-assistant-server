package vad

import (
	"fmt"
	"os"
	"sync"

	ort "github.com/yalue/onnxruntime_go"

	"audioserver/internal/ortenv"
)

const (
	// sileroChunkSamples is the exact number of PCM16 samples per Process
	// call: 512 samples = 32 ms at 16 kHz.
	sileroChunkSamples = 512

	// pcm16Scale maps int16 samples into float32 audio in [-1, 1).
	pcm16Scale = float32(1) / float32(32768)

	// sileroSampleRate is the sample rate announced to the model's `sr`
	// input, in Hz. The audio invariant is PCM16LE mono 16 kHz.
	sileroSampleRate int64 = 16000

	// sileroContextSamples is the trailing-audio context the official
	// silero-vad 6.3 streaming algorithm (utils_vad.py OnnxWrapper) prepends
	// to each 512-sample chunk: the model is fed 64+512 = 576 samples and
	// carries the last 64 samples forward as context. Without it the model
	// scores real speech near zero (~0.03) on this export.
	sileroContextSamples = 64

	// sileroInputWidth is the model `input` sequence width: context + chunk.
	sileroInputWidth = sileroContextSamples + sileroChunkSamples
)

// The silero-vad 6.3 16k op15 export (models/vad/silero_vad.onnx) has the
// signature (inspected at runtime via onnxruntime_go.GetInputOutputInfo):
//
//	inputs:
//	  input  [batch, sequence] float32   audio; the official 6.3 streaming
//	                                      algorithm feeds sequence = 576
//	                                      (64 context + 512 chunk samples)
//	  state  [2, batch, 128]   float32   hidden state, zero on Reset
//	  sr     []                 int64     sample-rate scalar (REQUIRED by
//	                                      this export; omitting it fails the
//	                                      run with "Missing Input: sr")
//	outputs:
//	  output [batch, 1]        float32   speech probability
//	  stateN [2, batch, 128]   float32   next hidden state
//
// Notes vs. the task brief's expectations:
//   - The state hidden dimension is 128 in this export (not the 64 some
//     older silero releases use) and the next-state output is named
//     `stateN`; both are discovered from the model rather than hardcoded.
//   - `sr` is fed as a rank-1 [1] int64 tensor because onnxruntime_go
//     v1.25.0 cannot create rank-0 tensors (Shape.Validate rejects empty
//     shapes); onnxruntime accepts the [1] shape for this scalar input and
//     produces identical probabilities to a true scalar.
//   - The 64-sample context prepend is required for correct detection on
//     this export (verified against the Python silero-vad 6.3 wrapper
//     algorithm): feeding bare 512-sample windows scores real speech at
//     ~0.03. The VAD interface still consumes exactly 512 samples per
//     Process call; the wrapper carries the context internally.

// findOnnxRuntimeLibrary resolves the shared onnxruntime library for dlopen
// through the shared ortenv resolver (final-review I2: the former private
// sync.Once + IsInitialized guard was a cross-package check-then-act race —
// two packages first-initializing concurrently left the loser permanently
// in error state). The package-local name stays because
// silero_env_test.go's foreign-init test pre-initializes the environment
// through it before NewSilero runs.
func findOnnxRuntimeLibrary() string { return ortenv.FindLibrary() }

// sileroVAD is the onnxruntime_go-backed VAD implementation.
type sileroVAD struct {
	mu sync.Mutex

	session     *ort.AdvancedSession
	audio       *ort.Tensor[float32] // input  [1, 576] = context + scaled PCM
	state       *ort.Tensor[float32] // input  [2, 1, H] hidden state
	sr          *ort.Tensor[int64]   // input  [1] sample rate (nil if the export has no sr input)
	probability *ort.Tensor[float32] // output [1, 1] speech probability
	nextState   *ort.Tensor[float32] // output [2, 1, H] next hidden state

	// context holds the trailing sileroContextSamples audio samples (in
	// [-1,1) float32) prepended to the next chunk, per the official
	// silero-vad 6.3 streaming algorithm. Zeroed by Reset.
	context []float32

	closed bool
}

// NewSilero creates a stateful Silero VAD wrapper around the ONNX model at
// modelPath. The model's input/output names and shapes are inspected on
// first use and wired dynamically, so export-to-export naming differences
// (e.g. `state` vs `next_state`) are absorbed here. A missing model file
// yields an error naming the path and pointing at scripts/fetch_models.sh.
func NewSilero(modelPath string) (VAD, error) {
	if _, err := os.Stat(modelPath); err != nil {
		return nil, fmt.Errorf("vad: Silero VAD model file %q not found; run scripts/fetch_models.sh", modelPath)
	}
	if err := ortenv.Ensure(); err != nil {
		return nil, fmt.Errorf("vad: initializing onnxruntime environment: %w", err)
	}

	inputs, outputs, err := ort.GetInputOutputInfo(modelPath)
	if err != nil {
		return nil, fmt.Errorf("vad: inspecting model %q: %w", modelPath, err)
	}

	audioInfo, stateInfo, srInfo, err := classifyInputs(modelPath, inputs)
	if err != nil {
		return nil, err
	}
	probInfo, nextStateInfo, err := classifyOutputs(modelPath, outputs)
	if err != nil {
		return nil, err
	}

	// Concrete shapes: batch = 1, audio sequence = 512; state keeps the
	// model's hidden dims with any symbolic (negative) dimension pinned to 1.
	stateShape := concreteShape(stateInfo.Dimensions)
	probShape := concreteShape(probInfo.Dimensions)

	s := &sileroVAD{
		context: make([]float32, sileroContextSamples),
	}
	cleanup := func() {
		// Destroy each tensor individually: a typed-nil pointer boxed in an
		// interface would not compare equal to nil.
		if s.audio != nil {
			_ = s.audio.Destroy()
		}
		if s.state != nil {
			_ = s.state.Destroy()
		}
		if s.probability != nil {
			_ = s.probability.Destroy()
		}
		if s.nextState != nil {
			_ = s.nextState.Destroy()
		}
		if s.sr != nil {
			_ = s.sr.Destroy()
		}
	}

	s.audio, err = ort.NewTensor[float32](ort.NewShape(1, sileroInputWidth), make([]float32, sileroInputWidth))
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("vad: creating audio input tensor: %w", err)
	}
	s.state, err = ort.NewTensor[float32](stateShape, make([]float32, stateShape.FlattenedSize()))
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("vad: creating state input tensor: %w", err)
	}
	s.probability, err = ort.NewEmptyTensor[float32](probShape)
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("vad: creating probability output tensor: %w", err)
	}
	s.nextState, err = ort.NewEmptyTensor[float32](concreteShape(nextStateInfo.Dimensions))
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("vad: creating next-state output tensor: %w", err)
	}

	// Positional binding: names must line up with the value slices. The
	// sample-rate input is fed as rank-1 [1] because the wrapper cannot
	// create rank-0 tensors (see the file-top note); exports without an
	// int64 scalar/vector input simply omit it.
	inputNames := []string{audioInfo.Name, stateInfo.Name}
	inputValues := []ort.Value{s.audio, s.state}
	if srInfo != nil {
		srShape := ort.Shape{1}
		if len(srInfo.Dimensions) == 1 {
			srShape = concreteShape(srInfo.Dimensions)
		}
		s.sr, err = ort.NewTensor[int64](srShape, []int64{sileroSampleRate})
		if err != nil {
			cleanup()
			return nil, fmt.Errorf("vad: creating sample-rate input tensor: %w", err)
		}
		inputNames = append(inputNames, srInfo.Name)
		inputValues = append(inputValues, s.sr)
	}
	outputNames := []string{probInfo.Name, nextStateInfo.Name}
	outputValues := []ort.Value{s.probability, s.nextState}

	s.session, err = ort.NewAdvancedSession(modelPath, inputNames, outputNames, inputValues, outputValues, nil)
	if err != nil {
		cleanup()
		return nil, fmt.Errorf("vad: creating onnxruntime session for %q: %w", modelPath, err)
	}
	return s, nil
}

// classifyInputs picks the audio, hidden-state, and (optionally) sample-rate
// inputs out of the model's declared inputs by rank and element type. srInfo
// is nil when the export declares no int64 rank-0/rank-1 input.
func classifyInputs(modelPath string, inputs []ort.InputOutputInfo) (audio, state ort.InputOutputInfo, srInfo *ort.InputOutputInfo, err error) {
	for i := range inputs {
		in := inputs[i]
		if in.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		switch {
		case in.DataType == ort.TensorElementDataTypeFloat && len(in.Dimensions) == 2 && audio.Name == "":
			audio = in
		case in.DataType == ort.TensorElementDataTypeFloat && len(in.Dimensions) == 3 && state.Name == "":
			state = in
		case in.DataType == ort.TensorElementDataTypeInt64 && len(in.Dimensions) <= 1 && srInfo == nil:
			srInfo = &in
		}
	}
	if audio.Name == "" || state.Name == "" {
		return audio, state, nil, fmt.Errorf("vad: model %q: expected float32 audio input [batch,512] and hidden-state input [2,batch,H]; got %s", modelPath, describeIO(inputs))
	}
	return audio, state, srInfo, nil
}

// classifyOutputs picks the probability and next-state outputs out of the
// model's declared outputs by rank and element type.
func classifyOutputs(modelPath string, outputs []ort.InputOutputInfo) (prob, next ort.InputOutputInfo, err error) {
	for _, out := range outputs {
		if out.OrtValueType != ort.ONNXTypeTensor {
			continue
		}
		switch {
		case out.DataType == ort.TensorElementDataTypeFloat && len(out.Dimensions) == 2 && prob.Name == "":
			prob = out
		case out.DataType == ort.TensorElementDataTypeFloat && len(out.Dimensions) == 3 && next.Name == "":
			next = out
		}
	}
	if prob.Name == "" || next.Name == "" {
		return prob, next, fmt.Errorf("vad: model %q: expected float32 probability output [batch,1] and next-state output [2,batch,H]; got %s", modelPath, describeIO(outputs))
	}
	return prob, next, nil
}

func describeIO(list []ort.InputOutputInfo) string {
	out := ""
	for i, info := range list {
		if i > 0 {
			out += ", "
		}
		out += fmt.Sprintf("%s%v/%s", info.Name, []int64(info.Dimensions), info.DataType)
	}
	return out
}

// concreteShape replaces symbolic (non-positive) dimensions with 1.
func concreteShape(dims ort.Shape) ort.Shape {
	shape := make(ort.Shape, len(dims))
	for i, d := range dims {
		if d > 0 {
			shape[i] = d
		} else {
			shape[i] = 1
		}
	}
	return shape
}

// Process implements VAD.
func (s *sileroVAD) Process(chunk []int16) (float32, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return 0, fmt.Errorf("vad: Process called after Close")
	}
	if len(chunk) != sileroChunkSamples {
		return 0, fmt.Errorf("vad: Process requires exactly %d samples, got %d", sileroChunkSamples, len(chunk))
	}

	// Build the model input: [context | chunk], matching the official
	// silero-vad 6.3 OnnxWrapper (torch.cat([context, x], dim=1)).
	data := s.audio.GetData()
	copy(data[:sileroContextSamples], s.context)
	for i, v := range chunk {
		data[sileroContextSamples+i] = float32(v) * pcm16Scale
	}
	if err := s.session.Run(); err != nil {
		return 0, fmt.Errorf("vad: silero session run failed: %w", err)
	}

	// Carry the model's next hidden state forward as the next input state.
	copy(s.state.GetData(), s.nextState.GetData())

	// Carry the trailing context forward: the last 64 samples of the
	// extended input (= the last 64 samples of this chunk).
	copy(s.context, data[len(data)-sileroContextSamples:])

	return s.probability.GetData()[0], nil
}

// Reset implements VAD: zeroes the hidden-state tensor and the carried
// audio context.
func (s *sileroVAD) Reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.state != nil {
		s.state.ZeroContents()
	}
	for i := range s.context {
		s.context[i] = 0
	}
}

// Close implements VAD: destroys the session and all tensors. The shared
// onnxruntime environment is process-global and intentionally left alive.
func (s *sileroVAD) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true

	var firstErr error
	note := func(err error) {
		if err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if s.session != nil {
		note(s.session.Destroy())
		s.session = nil
	}
	if s.audio != nil {
		note(s.audio.Destroy())
		s.audio = nil
	}
	if s.state != nil {
		note(s.state.Destroy())
		s.state = nil
	}
	if s.probability != nil {
		note(s.probability.Destroy())
		s.probability = nil
	}
	if s.nextState != nil {
		note(s.nextState.Destroy())
		s.nextState = nil
	}
	if s.sr != nil {
		note(s.sr.Destroy())
		s.sr = nil
	}
	return firstErr
}
