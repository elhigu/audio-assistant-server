package wakeword

// This file ports openwakeword 0.4.0's streaming mel frontend — the
// AudioFeatures class in
// .venv/lib/python3.12/site-packages/openwakeword/utils.py — together with
// the per-window feature extraction that Model.predict performs
// (.venv/lib/python3.12/site-packages/openwakeword/model.py).
//
// IMPORTANT (spec open-risk "frontend parity"): the oracle frontend is NOT a
// librosa-style mel filterbank. It runs three bundled ONNX graphs, and this
// port runs the SAME graphs via onnxruntime_go so the numerics match the
// oracle by construction:
//
//  1. melspectrogram.onnx (Google speech_embedding STFT front end): fed the
//     raw int16 samples cast to float32 — NO /32768 scaling — producing
//     N/160-3 frames of 32 mel bins, then transformed as spec/10 + 2.
//  2. embedding_model.onnx: fed the last 76-frame mel window as [1,76,32,1]
//     every 80 ms, producing a 96-dim embedding.
//  3. the wakeword network (hey_jarvis_v0.1.onnx): fed the last 16
//     embeddings as [1,16,96], producing the score.
//
// Streaming state, transcribed from the oracle:
//
//   - raw_data_buffer: deque(maxlen=160000) of int16 samples; each update
//     feeds the last (1280 + 160*3) = 1760 samples to the mel model (the
//     device's FIRST window feeds 1280 — the buffer only holds those yet).
//   - melspectrogram_buffer: initialized to np.ones((76, 32)) (ones, NOT
//     zeros), vstacked per update, capped at the last 970 rows
//     (melspectrogram_max_len = 10*97).
//   - feature_buffer: initialized with the embeddings of 160000 zeros
//     (10 s of silence → 116 embedding rows), vstacked per update, capped at
//     the last 120 rows (feature_buffer_max_len).
//   - Model.predict zeros every score until the device's prediction buffer
//     holds 5 frames (the "initialization window"), then appends.
//
// The pipeline below was validated against the real openwakeword Model
// bit-exactly in a Python prototype (worst |delta| = 0.0 over all four
// fixtures); parity_test.go re-checks it through the Go path at the plan's
// fixed ±0.02 per-window tolerance.

import (
	"fmt"
	"os"
	"path/filepath"

	ort "github.com/yalue/onnxruntime_go"

	"audioserver/internal/ortenv"
)

const (
	// rawBufferSamples is the oracle raw_data_buffer deque maxlen (sr*10 =
	// 160000 samples = 10 s).
	rawBufferSamples = 160000

	// melTailSamples is the raw-sample count each steady-state update feeds
	// the mel model: the 1280-sample window plus 160*3 samples of context
	// (oracle: `list(self.raw_data_buffer)[-n_samples-160*3:]`).
	melTailSamples = windowSamples + 160*3 // 1760

	// melInitSamples is the oracle's initialization clip: 10 s of silence
	// whose mel spectrogram pre-fills the feature buffer.
	melInitSamples = 160000

	// melRowLen is the mel-bin count per frame, fixed by
	// melspectrogram.onnx (oracle: `mel_bins = 32  # fixed by melspectrogram model`).
	melRowLen = 32

	// melMaxRows caps the mel frame buffer at 10*97 rows (oracle:
	// melspectrogram_max_len = 10*97).
	melMaxRows = 10 * 97

	// melWindowRows is the embedding window: 76 mel frames (oracle:
	// window_size = 76 in _get_embeddings / _streaming_features).
	melWindowRows = 76

	// melFrameStep is the embedding window stride in mel frames: 8 frames =
	// 80 ms (oracle: step_size = 8). One new embedding per 80 ms window.
	melFrameStep = 8

	// embRowLen is the embedding dimension, fixed by embedding_model.onnx
	// (oracle: `embedding_dim = 96  # fixed by embedding model`).
	embRowLen = 96

	// featureMaxRows caps the feature buffer at ~10 s of history (oracle:
	// feature_buffer_max_len = 120).
	featureMaxRows = 120

	// featureWindowRows is the number of embeddings the wakeword network
	// consumes per score (hey_jarvis_v0.1.onnx input [1, 16, 96]; oracle:
	// get_features(self.model_inputs[mdl]) with model_inputs = 16).
	featureWindowRows = 16
)

// melBinding groups the three mel-model graphs' per-length bindings: the
// melspectrogram input has a symbolic sample dimension, and onnxruntime_go
// binds fixed-shape tensors, so one session is created per distinct input
// length the oracle ever feeds it (160000 at construction, 1280 for the
// device's first window, 1760 steady-state).
type melBinding struct {
	session *ort.AdvancedSession
	input   *ort.Tensor[float32]
	output  *ort.Tensor[float32]
	rows    int // mel frames the output holds for this input length
}

func (b *melBinding) destroy() {
	if b.session != nil {
		_ = b.session.Destroy()
		b.session = nil
	}
	if b.input != nil {
		_ = b.input.Destroy()
		b.input = nil
	}
	if b.output != nil {
		_ = b.output.Destroy()
		b.output = nil
	}
}

// onnxScorer is one device's openwakeword pipeline: the AudioFeatures
// streaming state plus the three ONNX graphs. It is only ever used under
// the owning Scorer's mutex (mirroring the oracle's single service lock), so
// it carries no internal locking.
type onnxScorer struct {
	melInit   melBinding // input [1,160000], construction-time warmup only
	melWarm   melBinding // input [1,1280], device's first window
	melSteady melBinding // input [1,1760], every later window

	embSession *ort.AdvancedSession
	embInput   *ort.Tensor[float32] // [1,76,32,1]
	embOutput  *ort.Tensor[float32] // [1,1,1,96]

	wwSession *ort.AdvancedSession
	wwInput   *ort.Tensor[float32] // [1,16,96]
	wwOutput  *ort.Tensor[float32] // [1,1]

	// raw mirrors the oracle raw_data_buffer deque(maxlen=160000): samples
	// are appended and the oldest dropped once full.
	raw []int16

	// mel mirrors melspectrogram_buffer: rows of melRowLen floats,
	// initialized to melWindowRows rows of 1.0, capped at melMaxRows rows.
	mel []float32

	// features mirrors feature_buffer: rows of embRowLen floats,
	// pre-filled with 10 s-of-silence embeddings, capped at featureMaxRows.
	features []float32

	// predFrames counts appended predictions; the oracle zeros the score
	// while the prediction buffer holds fewer than 5 frames.
	predFrames int

	closed bool
}

// newONNXFactory returns a scorerFactory that builds a fresh per-device
// pipeline around the wakeword model at modelPath. The frontend models
// (melspectrogram.onnx, embedding_model.onnx) are resolved next to
// modelPath — staged there by scripts/fetch_models.sh — unless overridden
// by WAKEWORD_MELSPEC_MODEL / WAKEWORD_EMBEDDING_MODEL.
func newONNXFactory(modelPath string) scorerFactory {
	return func(deviceID string) (deviceScorer, error) {
		return newONNXScorer(modelPath)
	}
}

// resolveFrontendPaths checks the three model files exist and returns their
// paths. The wakeword model path is the caller's argument; the two frontend
// models default to siblings of it.
func resolveFrontendPaths(modelPath string) (wakewordPath, melPath, embPath string, err error) {
	if _, err := os.Stat(modelPath); err != nil {
		return "", "", "", fmt.Errorf("wakeword: model file %q not found; run scripts/fetch_models.sh", modelPath)
	}
	dir := filepath.Dir(modelPath)

	wakewordPath = modelPath
	melPath = os.Getenv("WAKEWORD_MELSPEC_MODEL")
	if melPath == "" {
		melPath = filepath.Join(dir, "melspectrogram.onnx")
	}
	embPath = os.Getenv("WAKEWORD_EMBEDDING_MODEL")
	if embPath == "" {
		embPath = filepath.Join(dir, "embedding_model.onnx")
	}

	for _, p := range []struct{ what, path string }{
		{"wakeword", wakewordPath},
		{"melspectrogram", melPath},
		{"embedding", embPath},
	} {
		if _, err := os.Stat(p.path); err != nil {
			return "", "", "", fmt.Errorf("wakeword: %s model file %q not found; run scripts/fetch_models.sh", p.what, p.path)
		}
	}
	return wakewordPath, melPath, embPath, nil
}

// newONNXScorer builds one device's pipeline: sessions, tensors, and the
// oracle's initialization state (ones-filled mel buffer + silence embeddings).
func newONNXScorer(modelPath string) (*onnxScorer, error) {
	wakewordPath, melPath, embPath, err := resolveFrontendPaths(modelPath)
	if err != nil {
		return nil, err
	}
	// Final-review I2: the process-global onnxruntime environment is owned
	// by internal/ortenv — a single shared sync.Once (a private per-package
	// guard raced across packages and could leave this scorer permanently
	// in error state). ortenv tolerates a foreign pre-initialized
	// environment.
	if err := ortenv.Ensure(); err != nil {
		return nil, fmt.Errorf("wakeword: initializing onnxruntime environment: %w", err)
	}

	// Single-threaded execution, matching the oracle (SessionOptions with
	// inter_op_num_threads = intra_op_num_threads = 1 in both model.py and
	// utils.py).
	opts, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("wakeword: creating session options: %w", err)
	}
	defer opts.Destroy()
	if err := opts.SetIntraOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("wakeword: SetIntraOpNumThreads: %w", err)
	}
	if err := opts.SetInterOpNumThreads(1); err != nil {
		return nil, fmt.Errorf("wakeword: SetInterOpNumThreads: %w", err)
	}

	o := &onnxScorer{}
	fail := func(what string, err error) (*onnxScorer, error) {
		o.destroyAll()
		return nil, fmt.Errorf("wakeword: %s: %w", what, err)
	}

	// --- mel spectrogram bindings, one per distinct input length ---------
	for _, spec := range []struct {
		binding *melBinding
		samples int64
	}{
		{&o.melInit, melInitSamples},
		{&o.melWarm, windowSamples},
		{&o.melSteady, melTailSamples},
	} {
		if err := o.buildMelBinding(melPath, spec.binding, spec.samples, opts); err != nil {
			return fail("creating melspectrogram binding", err)
		}
	}

	// --- embedding model ---------------------------------------------------
	embInName, embOutName, err := singleFloatIO(embPath)
	if err != nil {
		return fail("inspecting embedding model", err)
	}
	embInShape := ort.Shape{1, melWindowRows, melRowLen, 1}
	embOutShape := ort.Shape{1, 1, 1, embRowLen}
	o.embInput, err = ort.NewEmptyTensor[float32](embInShape)
	if err != nil {
		return fail("creating embedding input tensor", err)
	}
	o.embOutput, err = ort.NewEmptyTensor[float32](embOutShape)
	if err != nil {
		return fail("creating embedding output tensor", err)
	}
	o.embSession, err = ort.NewAdvancedSession(embPath, []string{embInName}, []string{embOutName},
		[]ort.Value{o.embInput}, []ort.Value{o.embOutput}, opts)
	if err != nil {
		return fail("creating embedding session", err)
	}

	// --- wakeword network ---------------------------------------------------
	wwInName, wwOutName, err := singleFloatIO(wakewordPath)
	if err != nil {
		return fail("inspecting wakeword model", err)
	}
	o.wwInput, err = ort.NewEmptyTensor[float32](ort.Shape{1, featureWindowRows, embRowLen})
	if err != nil {
		return fail("creating wakeword input tensor", err)
	}
	o.wwOutput, err = ort.NewEmptyTensor[float32](ort.Shape{1, 1})
	if err != nil {
		return fail("creating wakeword output tensor", err)
	}
	o.wwSession, err = ort.NewAdvancedSession(wakewordPath, []string{wwInName}, []string{wwOutName},
		[]ort.Value{o.wwInput}, []ort.Value{o.wwOutput}, opts)
	if err != nil {
		return fail("creating wakeword session", err)
	}

	// --- oracle initialization state ---------------------------------------
	// melspectrogram_buffer = np.ones((76, 32))
	o.mel = make([]float32, melWindowRows*melRowLen)
	for i := range o.mel {
		o.mel[i] = 1.0
	}
	// feature_buffer = _get_embeddings(np.zeros(160000, int16)): the mel
	// graph runs once over 10 s of zeros, then every full 76-frame window
	// (stride 8) becomes one embedding row.
	if err := o.seedFeatureBuffer(); err != nil {
		return fail("seeding feature buffer from silence", err)
	}
	return o, nil
}

// buildMelBinding creates one fixed-length session over the mel graph. The
// output frame count is N/160 - 3 (10 ms hop / 30 ms window / 3 frames of
// latency), matching the oracle's n_frames formula and the graph's symbolic
// 'time' dimension (verified: 1280→5, 1760→8, 160000→997).
func (o *onnxScorer) buildMelBinding(melPath string, b *melBinding, samples int64, opts *ort.SessionOptions) error {
	inName, outName, err := singleFloatIO(melPath)
	if err != nil {
		return err
	}
	rows := int(samples/160) - 3
	if rows <= 0 {
		return fmt.Errorf("mel input length %d produces no frames", samples)
	}
	b.rows = rows
	b.input, err = ort.NewEmptyTensor[float32](ort.Shape{1, samples})
	if err != nil {
		return err
	}
	b.output, err = ort.NewEmptyTensor[float32](ort.Shape{1, 1, int64(rows), melRowLen})
	if err != nil {
		return err
	}
	b.session, err = ort.NewAdvancedSession(melPath, []string{inName}, []string{outName},
		[]ort.Value{b.input}, []ort.Value{b.output}, opts)
	if err != nil {
		return err
	}
	return nil
}

// singleFloatIO returns the (single) float32 tensor input and output names
// of an ONNX model.
func singleFloatIO(path string) (inName, outName string, err error) {
	inputs, outputs, err := ort.GetInputOutputInfo(path)
	if err != nil {
		return "", "", err
	}
	for i := range inputs {
		if inputs[i].OrtValueType == ort.ONNXTypeTensor && inputs[i].DataType == ort.TensorElementDataTypeFloat {
			inName = inputs[i].Name
			break
		}
	}
	for i := range outputs {
		if outputs[i].OrtValueType == ort.ONNXTypeTensor && outputs[i].DataType == ort.TensorElementDataTypeFloat {
			outName = outputs[i].Name
			break
		}
	}
	if inName == "" || outName == "" {
		return "", "", fmt.Errorf("model %q: expected a single float32 tensor input and output", path)
	}
	return inName, outName, nil
}

// seedFeatureBuffer reproduces the oracle's AudioFeatures initialization:
// embeddings of 160000 zero samples pre-fill the feature buffer.
func (o *onnxScorer) seedFeatureBuffer() error {
	spec, err := o.runMelBinding(&o.melInit, nil)
	if err != nil {
		return err
	}
	for i := 0; i+melWindowRows <= len(spec)/melRowLen; i += melFrameStep {
		window := spec[i*melRowLen : (i+melWindowRows)*melRowLen]
		copy(o.embInput.GetData(), window)
		if err := o.embSession.Run(); err != nil {
			return fmt.Errorf("embedding run (silence seed): %w", err)
		}
		o.features = append(o.features, o.embOutput.GetData()...)
	}
	o.features = trimRows(o.features, embRowLen, featureMaxRows)
	if len(o.features)/embRowLen < featureWindowRows {
		return fmt.Errorf("silence seed produced %d embedding rows, want >= %d", len(o.features)/embRowLen, featureWindowRows)
	}
	return nil
}

// runMelBinding feeds raw samples (float32 cast of int16 — NO /32768
// scaling, exactly like the oracle's `x.astype(np.float32)`; a nil samples
// argument feeds the binding's zeros, used for the silence warmup) through
// one mel binding and returns the transformed spectrogram (spec/10 + 2,
// oracle melspec_transform) as a fresh slice of rows of melRowLen floats.
func (o *onnxScorer) runMelBinding(b *melBinding, samples []int16) ([]float32, error) {
	data := b.input.GetData()
	if samples == nil {
		for i := range data {
			data[i] = 0
		}
	} else {
		if len(data) != len(samples) {
			return nil, fmt.Errorf("wakeword: mel binding expects %d samples, got %d", len(data), len(samples))
		}
		for i, v := range samples {
			data[i] = float32(v)
		}
	}
	if err := b.session.Run(); err != nil {
		return nil, fmt.Errorf("wakeword: melspectrogram run: %w", err)
	}
	out := make([]float32, b.rows*melRowLen)
	copy(out, b.output.GetData())
	for i := range out {
		out[i] = out[i]/10 + 2
	}
	return out, nil
}

// Score implements the per-window openwakeword pipeline (oracle
// AudioFeatures.__call__ + Model.predict for a 1280-sample window).
func (o *onnxScorer) Score(window []int16) (float64, error) {
	if o.closed {
		return 0, fmt.Errorf("wakeword: scorer used after Close")
	}
	if len(window) != windowSamples {
		return 0, fmt.Errorf("wakeword: score window must hold %d samples, got %d", windowSamples, len(window))
	}

	// raw_data_buffer.extend(x); accumulated_samples += len(x). The deque
	// maxlen only ever matters at 160000 samples; the tail read below needs
	// just the last melTailSamples.
	o.raw = append(o.raw, window...)
	if over := len(o.raw) - rawBufferSamples; over > 0 {
		o.raw = append(o.raw[:0], o.raw[over:]...)
	}

	// _streaming_melspectrogram(accumulated_samples): the oracle feeds the
	// last (1280 + 480) raw samples. The device's FIRST window sees only the
	// 1280 samples buffered so far.
	tail := o.raw
	if len(tail) > melTailSamples {
		tail = tail[len(tail)-melTailSamples:]
	}
	binding := &o.melSteady
	switch len(tail) {
	case melTailSamples:
		binding = &o.melSteady
	case windowSamples:
		binding = &o.melWarm
	default:
		return 0, fmt.Errorf("wakeword: mel tail length %d has no bound graph (want %d or %d)", len(tail), melTailSamples, windowSamples)
	}
	spec, err := o.runMelBinding(binding, tail)
	if err != nil {
		return 0, err
	}

	// vstack onto the mel buffer, capped at the last melMaxRows rows.
	o.mel = append(o.mel, spec...)
	o.mel = trimRows(o.mel, melRowLen, melMaxRows)

	// One embedding per 80 ms window: the oracle loops over
	// accumulated_samples//1280 windows (exactly 1 here) and stacks the
	// embedding of the last melWindowRows mel rows, capped at the last
	// featureMaxRows rows.
	rows := len(o.mel) / melRowLen
	if rows >= melWindowRows {
		copy(o.embInput.GetData(), o.mel[(rows-melWindowRows)*melRowLen:])
		if err := o.embSession.Run(); err != nil {
			return 0, fmt.Errorf("wakeword: embedding run: %w", err)
		}
		o.features = append(o.features, o.embOutput.GetData()...)
		o.features = trimRows(o.features, embRowLen, featureMaxRows)
	}

	// get_features(16) -> the wakeword network.
	frows := len(o.features) / embRowLen
	if frows < featureWindowRows {
		return 0, fmt.Errorf("wakeword: feature buffer holds %d rows, want >= %d", frows, featureWindowRows)
	}
	copy(o.wwInput.GetData(), o.features[(frows-featureWindowRows)*embRowLen:])
	if err := o.wwSession.Run(); err != nil {
		return 0, fmt.Errorf("wakeword: scorer run: %w", err)
	}
	score := float64(o.wwOutput.GetData()[0])

	// Model.predict initialization window: scores are zeroed until the
	// prediction buffer holds predictionWarmupFrames frames.
	if o.predFrames < predictionWarmupFrames {
		score = 0
	}
	o.predFrames++
	return score, nil
}

// ResetPredictionBuffer implements deviceScorer: re-arm the warmup
// zeroing (oracle Model.reset() clears only the prediction buffer; the
// feature frontend deliberately persists).
func (o *onnxScorer) ResetPredictionBuffer() {
	o.predFrames = 0
}

// trimRows caps buf at maxRows*rowLen floats by dropping the oldest rows
// (numpy's `buf[-max_rows:, :]`).
func trimRows(buf []float32, rowLen, maxRows int) []float32 {
	maxLen := maxRows * rowLen
	if len(buf) > maxLen {
		return append(buf[:0], buf[len(buf)-maxLen:]...)
	}
	return buf
}

// Close destroys every session and tensor. Idempotent.
func (o *onnxScorer) Close() error {
	if o.closed {
		return nil
	}
	o.destroyAll()
	o.closed = true
	return nil
}

func (o *onnxScorer) destroyAll() {
	o.melInit.destroy()
	o.melWarm.destroy()
	o.melSteady.destroy()
	if o.embSession != nil {
		_ = o.embSession.Destroy()
		o.embSession = nil
	}
	if o.embInput != nil {
		_ = o.embInput.Destroy()
		o.embInput = nil
	}
	if o.embOutput != nil {
		_ = o.embOutput.Destroy()
		o.embOutput = nil
	}
	if o.wwSession != nil {
		_ = o.wwSession.Destroy()
		o.wwSession = nil
	}
	if o.wwInput != nil {
		_ = o.wwInput.Destroy()
		o.wwInput = nil
	}
	if o.wwOutput != nil {
		_ = o.wwOutput.Destroy()
		o.wwOutput = nil
	}
}
