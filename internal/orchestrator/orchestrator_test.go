package orchestrator

// Orchestrator tests: the integration hub is exercised entirely through its
// seams (scripted WakeWordProcessor, synthetic-prob-timeline VADFactory,
// recording Transcriber/Identifier) — no ONNX, no network, no LAN services.
//
// Timeline arithmetic (frame = 2048 B = 2 whole 1024-byte VAD chunks, step
// 80 ms, endpoint config min speech 100 ms / silence threshold 100 ms):
//
//	frame 0 (t0)        : wakeword triggers; frame's chunks rotate the pre-roll
//	                       ring, Trigger freezes it, VAD is created lazily
//	frames 1-3          : probs 0.9 (speech) — latches at frame 3 (160 ms span)
//	frames 4-6          : probs 0.1 (silence) — closes at frame 6's FIRST chunk
//	                       (run span 160 ms >= 100 ms threshold)
//	frame 7             : post-close, rotates the ring again
//
// so one utterance closes with PreAudio = 2048 B (frame 0) and PostAudio =
// 11 × 1024 B = 11264 B (frames 1-5 whole + frame 6's closing chunk).

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/endpoint"
	"audioserver/internal/events"
	"audioserver/internal/vad"
	"audioserver/internal/wakeword"
)

const (
	testPhrase    = "Hey Jarvis"
	testFrameSize = 2048 // 2 whole VAD chunks, no carry-over in flow tests
	testStep      = 80 * time.Millisecond

	// Exact strings pinned by the global constraints / review focus #3.
	fallbackTranscript = "[transcription unavailable]"
)

var errTest = errors.New("boom")

func testConfig() Config {
	return Config{
		Phrase: testPhrase,
		Endpoint: endpoint.Config{
			PreRollSeconds:          0.1, // ring = 3200 B
			MinSpeechMS:             100,
			SilenceThresholdSeconds: 0.1,
			MaxUtteranceSeconds:     5,
			MaxWaitForSpeechSeconds: 2,
			VadThreshold:            0.5,
			SampleRate:              16000,
		},
		SpeakerThreshold: 0.8,
	}
}

// detectionProbs is the synthetic VAD timeline for the 8-frame flow: six
// speech chunks (frames 1-3) then six silence chunks (frames 4-6).
func detectionProbs() []float32 {
	probs := make([]float32, 12)
	for i := range probs {
		if i < 6 {
			probs[i] = 0.9
		} else {
			probs[i] = 0.1
		}
	}
	return probs
}

// ---------------------------------------------------------------- fakes

// eventRecorder is a bus subscriber collecting published events.
type eventRecorder struct {
	mu     sync.Mutex
	events []events.Event
}

func newRecorder(bus *events.Bus) *eventRecorder {
	r := &eventRecorder{}
	// Distinct closure (bus dedupes by code pointer); one subscriber per bus.
	bus.Subscribe(func(e events.Event) {
		r.mu.Lock()
		r.events = append(r.events, e)
		r.mu.Unlock()
	})
	return r
}

func (r *eventRecorder) all() []events.Event {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.events)
}

func (r *eventRecorder) ofType(typ string) []events.Event {
	var out []events.Event
	for _, e := range r.all() {
		if e.EventType == typ {
			out = append(out, e)
		}
	}
	return out
}

func (r *eventRecorder) waitFor(t *testing.T, typ string) events.Event {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if got := r.ofType(typ); len(got) > 0 {
			return got[0]
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %q event (have %d events)", typ, len(r.all()))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// callLog records ordered collaborator calls (speaker_id before transcription).
type callLog struct {
	mu    sync.Mutex
	calls []string
}

func (l *callLog) add(name string) {
	l.mu.Lock()
	l.calls = append(l.calls, name)
	l.mu.Unlock()
}

func (l *callLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.calls)
}

// fakeWW is a scripted WakeWordProcessor. `script` receives the per-device
// call count (1-based). `err` (when set) fails every call. `gate`/`entered`
// support the channel-overflow test: `entered` closes on first entry, every
// call then blocks until `gate` is closed.
type fakeWW struct {
	mu      sync.Mutex
	calls   map[string]int
	script  func(call int, deviceID string) (wakeword.Result, error)
	err     error
	panics  bool
	gate    chan struct{}
	entered chan struct{}
	once    sync.Once
	// evicted records the device ids handed to Evict (the orchestrator's
	// bounded-device-table eviction seam; wakeword.Scorer.Evict is the real
	// implementation).
	evicted map[string]bool
	// evictBlock (set before build): Evict waits on it — the cleanup test
	// stands in for the real Evict waiting on a scorer lock held across a
	// lazy model load. evictStarted closes when the first blocked Evict
	// begins.
	evictBlock   chan struct{}
	evictStarted chan struct{}
	evictOnce    sync.Once
}

// Evict records deviceID as evicted by the orchestrator's device cap.
func (w *fakeWW) Evict(deviceID string) error {
	if w.evictBlock != nil {
		w.evictOnce.Do(func() { close(w.evictStarted) })
		<-w.evictBlock
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.evicted == nil {
		w.evicted = make(map[string]bool)
	}
	w.evicted[deviceID] = true
	return nil
}

// evictSnapshot copies the evicted-id set for test assertions.
func (w *fakeWW) evictSnapshot() map[string]bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	out := make(map[string]bool, len(w.evicted))
	for id, v := range w.evicted {
		out[id] = v
	}
	return out
}

func (w *fakeWW) Process(pcm []byte, deviceID string) (wakeword.Result, error) {
	if w.entered != nil {
		w.once.Do(func() { close(w.entered) })
	}
	if w.gate != nil {
		<-w.gate
	}
	if w.panics {
		panic("wakeword exploded")
	}
	w.mu.Lock()
	if w.calls == nil {
		w.calls = make(map[string]int)
	}
	w.calls[deviceID]++
	n := w.calls[deviceID]
	w.mu.Unlock()
	if w.err != nil {
		return wakeword.Result{}, w.err
	}
	if w.script != nil {
		return w.script(n, deviceID)
	}
	return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
}

// triggerFirstWW triggers on each device's first call only (a second Trigger
// would restart the capture and never close it).
func triggerFirstWW() *fakeWW {
	return &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
}

// fakeVAD replays a synthetic probability timeline; chunks past the end reuse
// the last probability. It enforces the real 512-sample contract and counts
// Reset calls (capture-start reset assertions).
type fakeVAD struct {
	probs      []float32
	mu         sync.Mutex
	idx        int
	closedFlag bool
	resets     int
}

func (v *fakeVAD) Reset() {
	v.mu.Lock()
	v.resets++
	v.mu.Unlock()
}

func (v *fakeVAD) resetCount() int {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.resets
}

func (v *fakeVAD) Process(chunk []int16) (float32, error) {
	if len(chunk) != 512 {
		return 0, errors.New("vad: chunk must be exactly 512 samples")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	if len(v.probs) == 0 {
		return 0, nil
	}
	if v.idx >= len(v.probs) {
		return v.probs[len(v.probs)-1], nil
	}
	p := v.probs[v.idx]
	v.idx++
	return p, nil
}

func (v *fakeVAD) Close() error {
	v.mu.Lock()
	v.closedFlag = true
	v.mu.Unlock()
	return nil
}

func (v *fakeVAD) isClosed() bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.closedFlag
}

// vadTracker builds VADFactory seams, one fresh fakeVAD per creation.
type vadTracker struct {
	mu   sync.Mutex
	vads []*fakeVAD
	err  error
}

func (tr *vadTracker) factory(probs []float32) VADFactory {
	return func() (vad.VAD, error) {
		tr.mu.Lock()
		defer tr.mu.Unlock()
		if tr.err != nil {
			return nil, tr.err
		}
		v := &fakeVAD{probs: probs}
		tr.vads = append(tr.vads, v)
		return v, nil
	}
}

func (tr *vadTracker) created() int {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return len(tr.vads)
}

func (tr *vadTracker) last() *fakeVAD {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if len(tr.vads) == 0 {
		return nil
	}
	return tr.vads[len(tr.vads)-1]
}

type fakeTranscriber struct {
	log *callLog
	mu  sync.Mutex
	fn  func(pcm []byte) (string, error)
}

func (t *fakeTranscriber) Transcribe(pcm []byte) (string, error) {
	t.log.add("transcription")
	if t.fn != nil {
		return t.fn(pcm)
	}
	return "start monitoring now", nil
}

type fakeIdentifier struct {
	log  *callLog
	err  error
	boom bool // panic instead of returning (exercises the worker's recover path)
}

func (i *fakeIdentifier) Identify(pcm []byte, threshold *float64) (*string, float64, error) {
	if i.boom {
		panic("identifier exploded")
	}
	i.log.add("speaker_id")
	if i.err != nil {
		return nil, 0, i.err
	}
	id := "speaker_a"
	return &id, 0.91, nil
}

// captureHandler counts WARN+-level records for the logging checks
// (frame-drop warnings and VAD/worker errors both surface at >= Warn).
type captureHandler struct {
	mu   sync.Mutex
	msgs []string
}

func (h *captureHandler) Enabled(context.Context, slog.Level) bool { return true }

func (h *captureHandler) Handle(_ context.Context, r slog.Record) error {
	if r.Level >= slog.LevelWarn {
		// Message PLUS rendered attributes: the rate-limit tests assert on
		// cumulative counts carried as attrs (failed_total, mirroring
		// dropped_total). All existing checks use Contains, so the
		// extension is additive.
		var b strings.Builder
		b.WriteString(r.Message)
		r.Attrs(func(a slog.Attr) bool {
			b.WriteString(" ")
			b.WriteString(a.Key)
			b.WriteString("=")
			b.WriteString(fmt.Sprintf("%v", a.Value))
			return true
		})
		h.mu.Lock()
		h.msgs = append(h.msgs, b.String())
		h.mu.Unlock()
	}
	return nil
}

func (h *captureHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *captureHandler) WithGroup(string) slog.Handler      { return h }

func (h *captureHandler) countOverflow() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, m := range h.msgs {
		if strings.Contains(m, "overflow") {
			n++
		}
	}
	return n
}

// ---------------------------------------------------------------- harness

type harness struct {
	orch  *Orchestrator
	store *events.Store
	rec   *eventRecorder
	log   *callLog
	ww    *fakeWW
	vads  *vadTracker
	tr    *fakeTranscriber
	vid   *fakeIdentifier
}

// build wires an Orchestrator over fakes; Shutdown runs at cleanup.
func build(t *testing.T, ww *fakeWW, vads *vadTracker, tr *fakeTranscriber, vid *fakeIdentifier, probs []float32) *harness {
	t.Helper()
	return buildWithCfg(t, nil, ww, vads, tr, vid, probs)
}

// buildWithCfg wires an Orchestrator over fakes with the test Config
// mutated (nil mutate = the defaults); Shutdown runs at cleanup.
func buildWithCfg(t *testing.T, mutate func(*Config), ww *fakeWW, vads *vadTracker, tr *fakeTranscriber, vid *fakeIdentifier, probs []float32) *harness {
	t.Helper()
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	log := &callLog{}
	depthFn := func(string) int { return 3 }
	// Typed-nil trap: a nil *fakeIdentifier passed as Identifier would be a
	// non-nil interface; the orchestrator's `vid == nil` contract needs a true
	// nil interface.
	var id Identifier
	if vid != nil {
		id = vid
	}
	cfg := testConfig()
	if mutate != nil {
		mutate(&cfg)
	}
	o := New(cfg, store, bus, ww, vads.factory(probs), tr, id, depthFn, nil)
	t.Cleanup(o.Shutdown)
	return &harness{orch: o, store: store, rec: rec, log: log, ww: ww, vads: vads, tr: tr, vid: vid}
}

func feed(o *Orchestrator, deviceID string, n int, fill byte, t0 time.Time) {
	pcm := bytes.Repeat([]byte{fill}, testFrameSize)
	for i := 0; i < n; i++ {
		o.OnFrame(audio.Frame{
			DeviceID:   deviceID,
			Timestamp:  t0.Add(time.Duration(i) * testStep),
			PCM16:      pcm,
			SampleRate: 16000,
			Channels:   1,
			SourceKind: "udp",
		})
	}
}

// waitDeviceLastSeen polls until the device's LastSeen equals want.
func waitDeviceLastSeen(t *testing.T, store *events.Store, deviceID string, want time.Time) events.DeviceStatus {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		for _, d := range store.Devices() {
			if d.DeviceID == deviceID && d.LastSeen.Equal(want) {
				return d
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s LastSeen %v (devices: %d)", deviceID, want, len(store.Devices()))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// ------------------------------------------------------------------ test 1

func TestOrchestrator_PositiveFlow_PublishesWakewordThenSpeech(t *testing.T) {
	// Both fakes record into ONE shared log for the order assertion.
	log := &callLog{}
	tr := &fakeTranscriber{log: log}
	vid := &fakeIdentifier{log: log}
	h := build(t, triggerFirstWW(), &vadTracker{}, tr, vid, detectionProbs())

	t0 := time.Now()
	feed(h.orch, "cam_1", 8, 0x01, t0)

	wd := h.rec.waitFor(t, "wakeword_detected")
	sd := h.rec.waitFor(t, "speech_detected")

	// Order: wakeword_detected published before speech_detected.
	all := h.rec.all()
	wi, si := -1, -1
	for i, e := range all {
		if e.EventType == "wakeword_detected" && wi < 0 {
			wi = i
		}
		if e.EventType == "speech_detected" && si < 0 {
			si = i
		}
	}
	if wi < 0 || si < 0 || wi >= si {
		t.Fatalf("event order wrong: wakeword_detected at %d, speech_detected at %d", wi, si)
	}

	// wakeword_detected fields: FRAME timestamp, phrase, scores [score].
	if wd.DeviceID != "cam_1" {
		t.Errorf("wakeword event device = %q, want cam_1", wd.DeviceID)
	}
	if !wd.Timestamp.Equal(t0) {
		t.Errorf("wakeword event timestamp = %v, want frame ts %v", wd.Timestamp, t0)
	}
	if wd.WakewordPhrase == nil || *wd.WakewordPhrase != testPhrase {
		t.Errorf("wakeword event phrase = %v, want %q", wd.WakewordPhrase, testPhrase)
	}
	if !slices.Equal(wd.WakewordScores, []float64{0.9}) {
		t.Errorf("wakeword event scores = %v, want [0.9]", wd.WakewordScores)
	}

	// speech_detected fields.
	if sd.DeviceID != "cam_1" {
		t.Errorf("speech event device = %q, want cam_1", sd.DeviceID)
	}
	if !sd.Timestamp.After(t0) {
		t.Errorf("speech event timestamp = %v, want after feed start %v", sd.Timestamp, t0)
	}
	if sd.WakewordPhrase == nil || *sd.WakewordPhrase != testPhrase {
		t.Errorf("speech event phrase = %v, want %q", sd.WakewordPhrase, testPhrase)
	}
	if !slices.Equal(sd.WakewordScores, []float64{0.9}) {
		t.Errorf("speech event scores = %v, want [0.9]", sd.WakewordScores)
	}
	if sd.SpeakerID == nil || *sd.SpeakerID != "speaker_a" {
		t.Errorf("speech event speaker_id = %v, want speaker_a", sd.SpeakerID)
	}
	if sd.SpeakerConfidence == nil || *sd.SpeakerConfidence != 0.91 {
		t.Errorf("speech event speaker_confidence = %v, want 0.91", sd.SpeakerConfidence)
	}
	if sd.Transcription == nil || *sd.Transcription != "start monitoring now" {
		t.Errorf("speech event transcription = %v, want %q", sd.Transcription, "start monitoring now")
	}
	if sd.Error != nil {
		t.Errorf("speech event error = %v, want nil", *sd.Error)
	}

	// Metadata: exact keys, int sizes, ISO triggered_at, stt path.
	if len(sd.Metadata) != 4 {
		t.Fatalf("metadata keys = %d (%v), want 4", len(sd.Metadata), sd.Metadata)
	}
	if got := sd.Metadata["pre_audio_bytes"]; got != 2048 {
		t.Errorf("pre_audio_bytes = %v (%T), want 2048", got, got)
	}
	if got := sd.Metadata["post_audio_bytes"]; got != 11264 {
		t.Errorf("post_audio_bytes = %v (%T), want 11264", got, got)
	}
	if got := sd.Metadata["triggered_at"]; got != events.FormatISO(t0) {
		t.Errorf("triggered_at = %v, want %q", got, events.FormatISO(t0))
	}
	// No stream factory in this harness: the buffered HTTP path carried it.
	if got := sd.Metadata["stt_path"]; got != "buffered" {
		t.Errorf("stt_path = %v (%T), want %q", got, got, "buffered")
	}

	// Speaker ID ran BEFORE transcription.
	if got := log.snapshot(); !slices.Equal(got, []string{"speaker_id", "transcription"}) {
		t.Errorf("call order = %v, want [speaker_id transcription]", got)
	}

	// Store state: device recorded with depthFn, scoreboard, last_detection pinned.
	d := waitDeviceLastSeen(t, h.store, "cam_1", t0.Add(7*testStep))
	if d.SourceKind != "udp" || !d.IngressOK || d.BufferDepthPackets != 3 {
		t.Errorf("device status = %+v, want source udp, ingress ok, depth 3", d)
	}
	if sb := h.store.WakewordScoreboard(); len(sb) != 1 || sb[testPhrase] <= 0 {
		t.Errorf("scoreboard = %v, want %q > 0", sb, testPhrase)
	}
	ld := h.store.LastDetection()
	if ld == nil || ld.EventType != "speech_detected" || ld.SpeakerID == nil || *ld.SpeakerID != "speaker_a" {
		t.Errorf("last_detection = %+v, want pinned speech_detected/speaker_a", ld)
	}

	// JSON contract: exactly the twelve pinned keys, ISO timestamp without offset.
	b, err := json.Marshal(sd)
	if err != nil {
		t.Fatalf("marshal event: %v", err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal event: %v", err)
	}
	wantKeys := []string{
		"event_type", "timestamp", "device_id", "wakeword_phrase", "wakeword_scores",
		"speaker_id", "speaker_confidence", "transcription", "position_share",
		"location", "error", "metadata",
	}
	if len(m) != len(wantKeys) {
		t.Errorf("event JSON has %d keys, want 12: %v", len(m), keysOf(m))
	}
	for _, k := range wantKeys {
		if _, ok := m[k]; !ok {
			t.Errorf("event JSON missing key %q", k)
		}
	}
	var ts string
	_ = json.Unmarshal(m["timestamp"], &ts)
	if !strings.Contains(ts, "T") || strings.Contains(ts, "+") || strings.Contains(ts, "Z") {
		t.Errorf("timestamp %q is not local ISO-8601 without offset", ts)
	}
}

func keysOf(m map[string]json.RawMessage) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}

// ------------------------------------------------------------------ test 2

func TestOrchestrator_NegativeFlow_NoEventsDeviceStillRecorded(t *testing.T) {
	log := &callLog{}
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		return wakeword.Result{Phrase: testPhrase, Score: 0.05}, nil // never triggers
	}}
	h := build(t, ww, &vadTracker{}, &fakeTranscriber{log: log}, &fakeIdentifier{log: log}, []float32{0})

	t0 := time.Now()
	feed(h.orch, "cam_2", 5, 0x02, t0)

	waitDeviceLastSeen(t, h.store, "cam_2", t0.Add(4*testStep))
	time.Sleep(150 * time.Millisecond) // give any incorrect processing a chance to land

	if got := h.rec.all(); len(got) != 0 {
		t.Errorf("events = %d (%v), want 0", len(got), got)
	}
	if got := log.snapshot(); len(got) != 0 {
		t.Errorf("collaborator calls = %v, want none", got)
	}
	if n := h.vads.created(); n != 0 {
		t.Errorf("VADs created = %d, want 0 (capture never started)", n)
	}
	if ld := h.store.LastDetection(); ld != nil {
		t.Errorf("last_detection = %+v, want nil", ld)
	}
}

// ------------------------------------------------------------------ test 3

func TestOrchestrator_IdentifierFailure_PublishesDetectionError(t *testing.T) {
	log := &callLog{}
	vid := &fakeIdentifier{log: log, err: errors.New("model exploded")}
	h := build(t, triggerFirstWW(), &vadTracker{}, &fakeTranscriber{log: log}, vid, detectionProbs())

	t0 := time.Now()
	feed(h.orch, "cam_1", 8, 0x01, t0)

	de := h.rec.waitFor(t, "detection_error")
	if de.DeviceID != "cam_1" {
		t.Errorf("detection_error device = %q, want cam_1", de.DeviceID)
	}
	if de.Error == nil || !strings.Contains(*de.Error, "model exploded") {
		t.Errorf("detection_error error = %v, want containing %q", de.Error, "model exploded")
	}

	// Exact pinned error string in the store's recent errors.
	want := "detection processing failed for cam_1: model exploded"
	if errs := h.store.RecentErrors(); !slices.Contains(errs, want) {
		t.Errorf("recent errors = %v, want containing %q", errs, want)
	}

	// The wakeword itself was still detected; no speech event; transcription
	// never ran (identify failed first).
	if len(h.rec.ofType("wakeword_detected")) == 0 {
		t.Error("no wakeword_detected event published")
	}
	time.Sleep(100 * time.Millisecond)
	if got := h.rec.ofType("speech_detected"); len(got) != 0 {
		t.Errorf("speech_detected events = %d, want 0", len(got))
	}
	if got := log.snapshot(); !slices.Equal(got, []string{"speaker_id"}) {
		t.Errorf("call log = %v, want [speaker_id] only", got)
	}
}

// ------------------------------------------------------------------ test 4

func TestOrchestrator_STTUnreachable_DegradesNotBlocks(t *testing.T) {
	t.Run("strict_error_surfaces_detection_error_other_device_flows", func(t *testing.T) {
		log := &callLog{}
		// Tagged PCM routes device A to the strict-mode error and device B to
		// success, proving one device's STT failure never blocks another.
		tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
			if len(pcm) > 0 && pcm[0] == 'A' {
				return "", errors.New("stt service unreachable at http://127.0.0.1:9899")
			}
			return "hello there", nil
		}}
		h := build(t, triggerFirstWW(), &vadTracker{}, tr, nil, detectionProbs())

		t0 := time.Now()
		feed(h.orch, "cam_a", 8, 'A', t0)
		feed(h.orch, "cam_b", 8, 'B', t0)

		de := h.rec.waitFor(t, "detection_error")
		sd := h.rec.waitFor(t, "speech_detected")

		if de.DeviceID != "cam_a" {
			t.Errorf("detection_error device = %q, want cam_a", de.DeviceID)
		}
		want := "detection processing failed for cam_a: stt service unreachable at http://127.0.0.1:9899"
		if errs := h.store.RecentErrors(); !slices.Contains(errs, want) {
			t.Errorf("recent errors = %v, want containing %q", errs, want)
		}
		if sd.DeviceID != "cam_b" {
			t.Errorf("speech_detected device = %q, want cam_b (other device keeps processing)", sd.DeviceID)
		}
		if sd.Transcription == nil || *sd.Transcription != "hello there" {
			t.Errorf("cam_b transcription = %v, want %q", sd.Transcription, "hello there")
		}
	})

	t.Run("fallback_degrades_to_label_and_keeps_publishing", func(t *testing.T) {
		log := &callLog{}
		tr := &fakeTranscriber{log: log, fn: func(pcm []byte) (string, error) {
			// Fallback-mode contract: unreachable service → label + nil error.
			return fallbackTranscript, nil
		}}
		// vid == nil → speaker fields null.
		h := build(t, triggerFirstWW(), &vadTracker{}, tr, nil, detectionProbs())

		t0 := time.Now()
		feed(h.orch, "cam_1", 8, 0x01, t0)

		sd := h.rec.waitFor(t, "speech_detected")
		if sd.Transcription == nil || *sd.Transcription != fallbackTranscript {
			t.Errorf("transcription = %v, want %q", sd.Transcription, fallbackTranscript)
		}
		if sd.SpeakerID != nil || sd.SpeakerConfidence != nil {
			t.Errorf("speaker fields = (%v, %v), want both nil (vid not wired)", sd.SpeakerID, sd.SpeakerConfidence)
		}
		if got := h.rec.ofType("detection_error"); len(got) != 0 {
			t.Errorf("detection_error events = %d, want 0 (fallback never errors)", len(got))
		}
		if errs := h.store.RecentErrors(); len(errs) != 0 {
			t.Errorf("recent errors = %v, want none", errs)
		}
		waitDeviceLastSeen(t, h.store, "cam_1", t0.Add(7*testStep))
		// The degradation is surfaced user-visibly: exactly ONE stt_fallback
		// event (published before the speech_detected already waited for —
		// the bus is synchronous — so it is here too) carrying the
		// placeholder, the buffered path badge, and the utterance's
		// triggered_at. The sleep pins "exactly one" (no duplicates).
		time.Sleep(100 * time.Millisecond)
		fb := h.rec.ofType("stt_fallback")
		if len(fb) != 1 {
			t.Fatalf("stt_fallback events = %d, want exactly 1", len(fb))
		}
		if fb[0].DeviceID != "cam_1" {
			t.Errorf("stt_fallback device = %q, want cam_1", fb[0].DeviceID)
		}
		if fb[0].Transcription == nil || *fb[0].Transcription != fallbackTranscript {
			t.Errorf("stt_fallback transcription = %v, want %q", fb[0].Transcription, fallbackTranscript)
		}
		if got := fb[0].Metadata["stt_path"]; got != "buffered" {
			t.Errorf("stt_fallback stt_path = %v (%T), want %q", got, got, "buffered")
		}
		if got, _ := fb[0].Metadata["triggered_at"].(string); got == "" {
			t.Errorf("stt_fallback triggered_at = %v, want a non-empty ISO timestamp", fb[0].Metadata["triggered_at"])
		}
	})
}

// ------------------------------------------------------------------ test 5

func TestOrchestrator_ChannelOverflow_CountsDrops(t *testing.T) {
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })

	gate := make(chan struct{})    // never closed → worker blocks
	entered := make(chan struct{}) // closed on first Process entry
	ww := &fakeWW{gate: gate, entered: entered}
	log := &callLog{}

	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	o := New(testConfig(), store, bus, ww, (&vadTracker{}).factory(nil), &fakeTranscriber{log: log}, nil, nil, nil)

	// Cleanup runs LIFO, so Shutdown is registered FIRST and the closeGate
	// cleanup runs BEFORE it: on any failure exit (t.Fatalf/panic) the gate
	// opens and the wedged worker drains before pipelines.Wait — otherwise
	// Shutdown blocks forever and the suite hangs to the 10-minute timeout
	// instead of reporting the failure.
	var closeGate sync.Once
	t.Cleanup(func() { o.Shutdown() })
	t.Cleanup(func() { closeGate.Do(func() { close(gate) }) })

	t0 := time.Now()
	const total = 1100
	o.OnFrame(audio.Frame{DeviceID: "cam_ovf", Timestamp: t0, PCM16: bytes.Repeat([]byte{1}, testFrameSize), SampleRate: 16000, Channels: 1, SourceKind: "udp"})
	<-entered // device goroutine consumed frame 1 and is now blocked in Process

	start := time.Now()
	for i := 1; i < total; i++ {
		o.OnFrame(audio.Frame{
			DeviceID:   "cam_ovf",
			Timestamp:  t0.Add(time.Duration(i) * time.Millisecond),
			PCM16:      bytes.Repeat([]byte{byte(i)}, testFrameSize),
			SampleRate: 16000,
			Channels:   1,
			SourceKind: "udp",
		})
	}
	elapsed := time.Since(start)

	// Receiver never blocked: 1099 non-blocking pushes complete promptly even
	// though the single device goroutine is wedged.
	if elapsed > 2*time.Second {
		t.Errorf("pushing %d frames took %v, want < 2s (OnFrame must never block the receiver)", total, elapsed)
	}

	// 1 in flight + 1024 buffered → 1100 - 1025 = 75 drops, each counted.
	// The drop log is a rate-limited WARN (first drop, then at most one per
	// device per dropWarnInterval): all 75 drops land within one interval,
	// so exactly ONE warning fires — never per-drop log spam.
	if got := o.Drops("cam_ovf"); got != 75 {
		t.Errorf("drops = %d, want 75", got)
	}
	if got := h.countOverflow(); got != 1 {
		t.Errorf("overflow WARN logs = %d, want 1 (rate-limited per device)", got)
	}
	if got := rec.all(); len(got) != 0 {
		t.Errorf("events during overflow = %d, want 0 (nothing triggered)", len(got))
	}

	closeGate.Do(func() { close(gate) }) // drain happens in Shutdown cleanup
}

func TestOrchestrator_ChannelOverflow_WarnsAgainAfterInterval(t *testing.T) {
	// The drop WARN is rate-limited PER DEVICE per dropWarnInterval — the
	// shrunk interval here exercises the repeat-warn path without real-time
	// waits (a wedged consumer that stays wedged must keep surfacing).
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })
	origInterval := dropWarnInterval
	dropWarnInterval = 200 * time.Millisecond
	t.Cleanup(func() { dropWarnInterval = origInterval })

	gate := make(chan struct{})    // never closed → worker blocks
	entered := make(chan struct{}) // closed on first Process entry
	ww := &fakeWW{gate: gate, entered: entered}

	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	o := New(testConfig(), store, bus, ww, (&vadTracker{}).factory(nil), &fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	// LIFO cleanup: Shutdown registered first so closeGate runs before it and
	// the gated worker is unblocked before pipelines.Wait (see the cam_ovf
	// test's comment) — a failing assertion must report, not hang the suite.
	var closeGate sync.Once
	t.Cleanup(func() { o.Shutdown() })
	t.Cleanup(func() { closeGate.Do(func() { close(gate) }) })

	t0 := time.Now()
	frame := func(i int) audio.Frame {
		return audio.Frame{
			DeviceID:   "cam_wrn",
			Timestamp:  t0.Add(time.Duration(i) * time.Millisecond),
			PCM16:      bytes.Repeat([]byte{byte(i)}, testFrameSize),
			SampleRate: 16000,
			Channels:   1,
			SourceKind: "udp",
		}
	}
	o.OnFrame(frame(0))
	<-entered // pipeline wedged in Process; the channel fills from here

	for i := 1; i < 1100; i++ { // wave 1: 75 drops → exactly 1 warn
		o.OnFrame(frame(i))
	}
	if got := h.countOverflow(); got != 1 {
		t.Fatalf("wave 1: overflow warns = %d, want 1", got)
	}

	time.Sleep(300 * time.Millisecond) // > dropWarnInterval

	for i := 1100; i < 1200; i++ { // wave 2: 100 more drops → a second warn
		o.OnFrame(frame(i))
	}
	if got := o.Drops("cam_wrn"); got != 175 {
		t.Errorf("drops = %d, want 175 (75 + 100)", got)
	}
	if got := h.countOverflow(); got != 2 {
		t.Errorf("overflow warns = %d, want 2 (one per interval per device)", got)
	}
	closeGate.Do(func() { close(gate) })
}

// ------------------------------------------------- supporting unit tests

func TestRechunker_CarryOver(t *testing.T) {
	p := &devicePipeline{}

	c1 := p.rechunk(bytes.Repeat([]byte{1}, 1500))
	if len(c1) != 1 || len(c1[0]) != 1024 {
		t.Fatalf("first rechunk: %d chunks, want 1×1024 B", len(c1))
	}

	c2 := p.rechunk(bytes.Repeat([]byte{2}, 1024))
	// carry 476×0x01 + 1024×0x02 = 1500 → one whole chunk + 476 B carry.
	if len(c2) != 1 || len(c2[0]) != 1024 {
		t.Fatalf("second rechunk: %d chunks, want 1×1024 B", len(c2))
	}
	if !bytes.Equal(c2[0][:476], bytes.Repeat([]byte{1}, 476)) {
		t.Error("carried bytes not emitted first")
	}
	if !bytes.Equal(c2[0][476:], bytes.Repeat([]byte{2}, 548)) {
		t.Error("new bytes not emitted after carry")
	}

	c3 := p.rechunk(bytes.Repeat([]byte{3}, 2560))
	// carry 476×0x02 + 2560×0x03 = 3036 → two whole chunks + 988 B carry.
	if len(c3) != 2 {
		t.Fatalf("third rechunk: %d chunks, want 2", len(c3))
	}
	if len(p.carry) != 988 {
		t.Errorf("carry = %d B, want 988", len(p.carry))
	}
}

func TestOrchestrator_Shutdown_DrainsFramesAndClosesVADs(t *testing.T) {
	log := &callLog{}
	h := build(t, triggerFirstWW(), &vadTracker{}, &fakeTranscriber{log: log}, &fakeIdentifier{log: log}, detectionProbs())

	t0 := time.Now()
	feed(h.orch, "cam_1", 8, 0x01, t0)

	// Shutdown immediately: buffered frames must still be processed (drain),
	// the closed utterance must still be detected by the joined worker, and
	// the VAD must close. All of this is guaranteed when Shutdown returns.
	h.orch.Shutdown()

	waitDeviceLastSeen(t, h.store, "cam_1", t0.Add(7*testStep))
	if sd := h.rec.ofType("speech_detected"); len(sd) != 1 {
		t.Errorf("speech_detected after shutdown drain = %d, want 1 (worker join processes the closed utterance)", len(sd))
	}
	if len(h.rec.ofType("wakeword_detected")) != 1 {
		t.Errorf("wakeword_detected after drain = %d, want 1", len(h.rec.ofType("wakeword_detected")))
	}
	v := h.vads.last()
	if v == nil {
		t.Fatal("no VAD was created (capture never started)")
	}
	if !v.isClosed() {
		t.Error("VAD not closed by Shutdown")
	}

	// Idempotent: a second Shutdown must be a no-op (cleanup calls it again).
	h.orch.Shutdown()
}

func TestOrchestrator_WakewordError_SetsComponentStatusAndSkipsFrame(t *testing.T) {
	log := &callLog{}
	ww := &fakeWW{err: errors.New("scorer boom")}
	h := build(t, ww, &vadTracker{}, &fakeTranscriber{log: log}, &fakeIdentifier{log: log}, nil)

	t0 := time.Now()
	feed(h.orch, "cam_1", 1, 0x01, t0)

	deadline := time.Now().Add(5 * time.Second)
	for h.store.ComponentStatus()["wakeword"] != "error" {
		if time.Now().After(deadline) {
			t.Fatal("component status wakeword never set to error")
		}
		time.Sleep(2 * time.Millisecond)
	}
	// Frame skipped: no score recorded, no events.
	if sb := h.store.WakewordScoreboard(); len(sb) != 0 {
		t.Errorf("scoreboard = %v, want empty (frame skipped)", sb)
	}
	if got := h.rec.all(); len(got) != 0 {
		t.Errorf("events = %d, want 0", len(got))
	}
	waitDeviceLastSeen(t, h.store, "cam_1", t0) // status update still happened
}

func TestOrchestrator_WakewordPanic_ContainedNotFatal(t *testing.T) {
	log := &callLog{}
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 {
			panic("wakeword exploded")
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	h := build(t, ww, &vadTracker{}, &fakeTranscriber{log: log}, nil, nil)

	t0 := time.Now()
	feed(h.orch, "cam_1", 3, 0x01, t0)

	// The panicking frame is dropped and logged, later frames keep flowing.
	d := waitDeviceLastSeen(t, h.store, "cam_1", t0.Add(2*testStep))
	if !d.IngressOK {
		t.Error("device status not recorded after contained panic")
	}
}

// ------------------------------------------------- VAD health surfacing

// countWith counts captured records whose message contains sub.
func (h *captureHandler) countWith(sub string) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, m := range h.msgs {
		if strings.Contains(m, sub) {
			n++
		}
	}
	return n
}

// waitForComponentStatus polls until the named component holds want.
func waitForComponentStatus(t *testing.T, store *events.Store, name, want string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if store.ComponentStatus()[name] == want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("component %q never reached %q (status: %v)", name, want, store.ComponentStatus())
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestOrchestrator_VADFactoryFailure_SurfacesComponentError(t *testing.T) {
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })

	tr := &vadTracker{err: errTest}
	hn := build(t, triggerFirstWW(), tr, &fakeTranscriber{log: &callLog{}}, nil, nil)

	t0 := time.Now()
	feed(hn.orch, "cam_vad", 2, 0x01, t0)
	hn.rec.waitFor(t, "wakeword_detected")

	// The factory error must surface in the store (spec anti-goal: VAD
	// failures are never log-only) — and keep being logged.
	waitForComponentStatus(t, hn.store, "vad", "error")
	if got := h.countWith("vad creation failed"); got != 1 {
		t.Errorf("vad creation failed logs = %d, want 1", got)
	}
}

func TestOrchestrator_VADCreationOK_SurfacesComponentOK(t *testing.T) {
	tr := &vadTracker{}
	hn := build(t, triggerFirstWW(), tr, &fakeTranscriber{}, nil, detectionProbs())

	t0 := time.Now()
	feed(hn.orch, "cam_vad", 1, 0x01, t0)
	hn.rec.waitFor(t, "wakeword_detected")

	waitForComponentStatus(t, hn.store, "vad", "ok")
}

func TestOrchestrator_VADProcessError_SurfacesErrorAndRecovers(t *testing.T) {
	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })

	// First VAD fails its first Process call (then it would be healthy, but
	// the orchestrator drops the broken VAD, so it is never called again);
	// the second creation is a plain healthy VAD.
	first := &errVAD{probs: detectionProbs(), failN: 1}
	second := &fakeVAD{probs: detectionProbs()}
	seq := 0
	factory := func() (vad.VAD, error) {
		seq++
		if seq == 1 {
			return first, nil
		}
		return second, nil
	}
	// Trigger on calls 1 and 8: the first capture runs on the broken VAD,
	// the second re-creates a healthy one (the broken VAD was dropped).
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 || call == 8 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	o := New(testConfig(), store, bus, ww, factory, &fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	// Capture 1: frames at calls 1-7. Call 1 triggers (VAD #1 created,
	// status ok); frame 1's first chunk hits the Process error → status
	// error, ONE log, the VAD is dropped — and the lost VAD ENDS THE
	// SPEECH (finding 7): the capture closes as end-of-speech there, and
	// the later frames rotate the idle pre-roll ring instead of riding the
	// NaN sentinel to the cap.
	feed(o, "cam_vad", 7, 0x01, t0)
	rec.waitFor(t, "wakeword_detected")
	waitForComponentStatus(t, store, "vad", "error")

	// Rate-limit: the dying VAD is dropped and the transition logged once —
	// never per chunk.
	if got := h.countWith("vad processing failed"); got != 1 {
		t.Errorf("vad processing failed logs = %d, want 1 (transition-only logging)", got)
	}

	// Capture 2: call 8 re-triggers; ensureVAD re-creates because the
	// broken VAD was dropped (factory called a second time), and the fresh
	// creation flips the status back to ok.
	feed(o, "cam_vad", 9, 0x02, t0.Add(time.Second))
	waitForComponentStatus(t, store, "vad", "ok")
	// The ok status can only come from the SECOND creation, which proves the
	// broken VAD was dropped and re-created at the next Trigger.
	if got := seq; got != 2 {
		t.Errorf("factory calls = %d, want 2 (broken VAD dropped, re-created at next Trigger)", got)
	}
	// Recovery is end-to-end: the restarted capture closes and transcribes.
	rec.waitFor(t, "speech_detected")
}

// ------------------------------------------------- voiceid health surfacing

// toggleIdentifier is a mutex-guarded Identifier whose failure can be
// flipped between utterances — the embedder-failure health-surfacing test
// needs a seam that is healthy for one capture and broken for the next.
type toggleIdentifier struct {
	mu   sync.Mutex
	fail bool
}

func (i *toggleIdentifier) Identify(pcm []byte, threshold *float64) (*string, float64, error) {
	i.mu.Lock()
	fail := i.fail
	i.mu.Unlock()
	if fail {
		return nil, 0, errTest
	}
	id := "speaker_a"
	return &id, 0.91, nil
}

func (i *toggleIdentifier) setFail(v bool) {
	i.mu.Lock()
	i.fail = v
	i.mu.Unlock()
}

func TestOrchestrator_VoiceIDFailure_SurfacesComponentErrorAndRecovers(t *testing.T) {
	// Spec anti-goal (the mandate that added "vad" to healthComponents):
	// a broken speaker embedder must surface in /api/health, not only in
	// the detection_error logs — otherwise a missing libonnxruntime or a
	// corrupted resemblyzer.onnx yields detection_error per utterance
	// while /api/health says "ok".
	vid := &toggleIdentifier{fail: true}
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	// Trigger on calls 1 and 8: two captures on the same device. The VAD
	// timeline CYCLES (its Reset rewinds) so the second capture on the
	// cached VAD still closes — same pattern as the capture-start reset
	// test.
	v := &cyclicVAD{probs: detectionProbs()}
	factory := func() (vad.VAD, error) { return v, nil }
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 || call == 8 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	o := New(testConfig(), store, bus, ww, factory,
		&fakeTranscriber{log: &callLog{}}, vid, nil, nil)
	// LIFO cleanup: Shutdown registered first so any failure exit still
	// drains the worker before pipelines.Wait (see the cam_ovf comment).
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	feed(o, "cam_vid", 7, 0x01, t0)
	rec.waitFor(t, "detection_error") // the Identify failure closed utterance 1
	waitForComponentStatus(t, store, "voiceid", "error")

	// Recovery: a healthy embedder flips the component back to ok on the
	// NEXT successful Identify — no restart.
	vid.setFail(false)
	feed(o, "cam_vid", 9, 0x02, t0.Add(time.Second))
	rec.waitFor(t, "speech_detected") // utterance 2 closed and identified
	waitForComponentStatus(t, store, "voiceid", "ok")
}

func TestSetVoiceIDStatus_TransitionGuarded(t *testing.T) {
	// The store write is transition-guarded exactly like setVADStatus: an
	// embedder failing on every utterance must not churn the store per
	// failure — only the change is reported.
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	o := New(testConfig(), store, bus, &fakeWW{}, nil, &fakeTranscriber{}, nil, nil, nil)
	t.Cleanup(o.Shutdown)

	if !o.setVoiceIDStatus("error") {
		t.Error("first error write must report a change")
	}
	if o.setVoiceIDStatus("error") {
		t.Error("identical repeat must be suppressed (transition guard)")
	}
	if got := store.ComponentStatus()["voiceid"]; got != "error" {
		t.Errorf("voiceid component = %q, want error", got)
	}
	if !o.setVoiceIDStatus("ok") {
		t.Error("error → ok must report a change")
	}
	if o.setVoiceIDStatus("ok") {
		t.Error("identical ok repeat must be suppressed (transition guard)")
	}
	if got := store.ComponentStatus()["voiceid"]; got != "ok" {
		t.Errorf("voiceid component = %q, want ok", got)
	}
}

// ------------------------------------------------- wakeword failure throttling

// waitWwCalls polls until fakeWW has recorded at least want calls for the
// device (every processed frame increments, including failing ones).
func waitWwCalls(t *testing.T, w *fakeWW, deviceID string, want int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		w.mu.Lock()
		n := w.calls[deviceID]
		w.mu.Unlock()
		if n >= want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d ww calls on %s (have %d)", want, deviceID, n)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// waitLogCount polls until captureHandler holds at least want records
// containing sub.
func waitLogCount(t *testing.T, h *captureHandler, sub string, want int) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if got := h.countWith(sub); got >= want {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %d log records containing %q (have %d)",
				want, sub, h.countWith(sub))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestOrchestrator_WakewordFailure_RateLimitedErrorLog(t *testing.T) {
	// A persistent wakeword failure (the realistic trigger: the model
	// factory failing from the wrong CWD, ~12-33 frames/sec/device) must
	// not flood the logs per frame: the ERROR is rate-limited per device
	// like the drop WARN (first failure, then at most one per
	// dropWarnInterval) and carries the cumulative failure count
	// (mirroring dropped_total).
	origInterval := dropWarnInterval
	dropWarnInterval = 200 * time.Millisecond
	t.Cleanup(func() { dropWarnInterval = origInterval })

	orig := slog.Default()
	h := &captureHandler{}
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(orig) })

	ww := &fakeWW{err: errTest} // every frame fails scoring
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	o := New(testConfig(), store, bus, ww, (&vadTracker{}).factory(nil),
		&fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	// LIFO cleanup: Shutdown registered first, matching the overflow tests'
	// ordering (a failing assertion must report, not hang the suite).
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	const wave1 = 30
	feed(o, "cam_ww", wave1, 0x01, t0)
	waitWwCalls(t, ww, "cam_ww", wave1)                 // every frame reached Process
	waitLogCount(t, h, "wakeword processing failed", 1) // the first ERROR fired
	time.Sleep(100 * time.Millisecond)                  // grace, still inside the interval

	if got := h.countWith("wakeword processing failed"); got != 1 {
		t.Errorf("wave 1: wakeword failure ERRORs = %d, want 1 (rate-limited per device)", got)
	}
	if got := h.countWith("failed_total=1"); got != 1 {
		t.Errorf("wave 1: records carrying failed_total=1 = %d, want 1 (cumulative count)", got)
	}

	time.Sleep(300 * time.Millisecond) // > dropWarnInterval

	feed(o, "cam_ww", 20, 0x02, t0.Add(time.Second))
	waitWwCalls(t, ww, "cam_ww", wave1+20)
	waitLogCount(t, h, "wakeword processing failed", 2) // a second ERROR fired
	if got := h.countWith("failed_total=31"); got != 1 {
		t.Errorf("wave 2: records carrying failed_total=31 = %d, want 1 (cumulative across waves)", got)
	}
}

// errVAD fails its first failN Process calls, then behaves like a healthy
// VAD replaying `probs`.
type errVAD struct {
	mu    sync.Mutex
	probs []float32
	idx   int
	failN int
	calls int
}

func (v *errVAD) Reset() {}

func (v *errVAD) Process(chunk []int16) (float32, error) {
	if len(chunk) != 512 {
		return 0, errors.New("vad: chunk must be exactly 512 samples")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	v.calls++
	if v.calls <= v.failN {
		return 0, errors.New("vad: onnx session is broken")
	}
	if v.idx >= len(v.probs) {
		return v.probs[len(v.probs)-1], nil
	}
	p := v.probs[v.idx]
	v.idx++
	return p, nil
}

func (v *errVAD) Close() error { return nil }

// ------------------------------------------------- capture-start VAD reset

func TestOrchestrator_CaptureStart_ResetsVADOncePerCapture(t *testing.T) {
	// The silero session is created lazily and cached, so hidden state from
	// the tail of utterance N-1 (or hours of idle) would bias the first
	// probabilities of utterance N. Reset must happen exactly once per NEW
	// capture (at its Trigger), never per frame.
	//
	// The VAD timeline CYCLES and its Reset rewinds the timeline: exactly
	// like the real detector, where Reset clears the hidden state so the
	// next capture's probabilities start from the beginning of the speech →
	// silence pattern. Without the capture-start Reset, capture 2 would run
	// on stale state and never close.
	v := &cyclicVAD{probs: detectionProbs()}
	created := 0
	factory := func() (vad.VAD, error) {
		created++
		return v, nil
	}
	// Trigger on calls 1 and 8: two captures on the same device.
	ww := &fakeWW{script: func(call int, deviceID string) (wakeword.Result, error) {
		if call == 1 || call == 8 {
			return wakeword.Result{Phrase: testPhrase, Score: 0.9, Triggered: true}, nil
		}
		return wakeword.Result{Phrase: testPhrase, Score: 0.1}, nil
	}}
	store := events.NewStore(50, 20, time.Now())
	bus := events.NewBus()
	rec := newRecorder(bus)
	o := New(testConfig(), store, bus, ww, factory, &fakeTranscriber{log: &callLog{}}, nil, nil, nil)
	t.Cleanup(o.Shutdown)

	t0 := time.Now()
	// Capture 1: frames at calls 1-7.
	feed(o, "cam_rst", 7, 0x01, t0)
	waitDeviceLastSeen(t, store, "cam_rst", t0.Add(6*testStep))
	if got := v.resetCount(); got != 1 {
		t.Errorf("Reset calls after capture 1 = %d, want 1 (exactly once per new capture, not per frame)", got)
	}
	if got := created; got != 1 {
		t.Errorf("VAD creations after capture 1 = %d, want 1", got)
	}

	// Capture 2: frames at calls 8-16. The cached VAD is reused (no second
	// creation) but gets a fresh Reset at the new capture's start — without
	// it the timeline would be exhausted and the capture would never close.
	feed(o, "cam_rst", 9, 0x02, t0.Add(time.Second))
	// Wait until the pipeline consumed feed 2's LAST frame (call 16); the
	// capture-2 Reset happened earlier, while processing its trigger frame.
	waitDeviceLastSeen(t, store, "cam_rst", t0.Add(time.Second+8*testStep))
	if got := created; got != 1 {
		t.Errorf("VAD creations after capture 2 = %d, want 1 (session cached across captures)", got)
	}
	if got := v.resetCount(); got != 2 {
		t.Errorf("Reset calls after capture 2 = %d, want 2 (fresh Reset per capture)", got)
	}
	// End-to-end proof: the second capture closes and transcribes.
	deadline := time.Now().Add(5 * time.Second)
	for len(rec.ofType("speech_detected")) < 2 {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for the second speech_detected (have %d)", len(rec.all()))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// cyclicVAD replays `probs` cyclically; Reset rewinds the timeline and counts
// the call (capture-start reset assertions).
type cyclicVAD struct {
	mu     sync.Mutex
	probs  []float32
	idx    int
	resets int
}

func (v *cyclicVAD) Reset() {
	v.mu.Lock()
	v.resets++
	v.idx = 0
	v.mu.Unlock()
}

func (v *cyclicVAD) resetCount() int {
	v.mu.Lock()
	defer v.mu.Unlock()
	return v.resets
}

func (v *cyclicVAD) Process(chunk []int16) (float32, error) {
	if len(chunk) != 512 {
		return 0, errors.New("vad: chunk must be exactly 512 samples")
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	p := v.probs[v.idx%len(v.probs)]
	v.idx++
	return p, nil
}

func (v *cyclicVAD) Close() error { return nil }
