package api

// HTTP API contract tests, mirroring the Python oracle's
// tests/contracts/test_api_contracts.py (adapted to httptest + JSON-decoded
// bodies): health shape and status aggregation, devices serialization and
// defaults, speakers inventory, every enroll status/string/check-order case
// (including empty-sample rejection with NO profile created and mid-enroll
// failure with rollback), and history ordering/limit semantics.
//
// Network hygiene: httptest servers and in-process fakes only — the LAN LM
// Studio / audio devices are never contacted.

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"audioserver/internal/diagnostics"
	"audioserver/internal/events"
	"audioserver/internal/telemetry"
	"audioserver/internal/voiceid"
)

// startedAt is the fixed store start time; its oracle-isoformat rendering is
// pinned in the health/devices/history expectations below.
var startedAt = time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)

const startedAtISO = "2026-12-10T12:00:00"

// samplePCM / sampleB are two distinct enrollment clips (oracle: SAMPLE_PCM).
var (
	samplePCM = bytes.Repeat([]byte{0x00, 0x01}, 100)
	sampleB   = bytes.Repeat([]byte{0x02, 0x03}, 100)
)

func b64encode(pcm []byte) string { return base64.StdEncoding.EncodeToString(pcm) }

// ---------------------------------------------------------------- harness

// newStore returns a store whose five canonical components are all "ok".
func newStore() *events.Store {
	store := events.NewStore(50, 20, startedAt)
	for _, name := range []string{"udp", "wakeword", "stt", "vad", "voiceid"} {
		store.SetComponentStatus(name, "ok")
	}
	return store
}

// newHarness starts an httptest server around NewRouter, filling in a fresh
// store (components all "ok") and bus when the caller left them unset. It
// returns the server plus the store and bus the router was wired with.
func newHarness(t *testing.T, deps Deps) (*httptest.Server, *events.Store, *events.Bus) {
	t.Helper()
	if deps.Store == nil {
		deps.Store = newStore()
	}
	if deps.Bus == nil {
		deps.Bus = events.NewBus()
	}
	srv := httptest.NewServer(NewRouter(deps))
	t.Cleanup(srv.Close)
	return srv, deps.Store, deps.Bus
}

// doJSON performs a request and decodes the body as a JSON object.
func doJSON(t *testing.T, method, url, body string) (*http.Response, map[string]any) {
	t.Helper()
	var rdr io.Reader
	if body != "" {
		rdr = strings.NewReader(body)
	}
	req, err := http.NewRequest(method, url, rdr)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	var parsed map[string]any
	if len(data) > 0 {
		if err := json.Unmarshal(data, &parsed); err != nil {
			t.Fatalf("%s %s: response is not a JSON object: %v (body %q)", method, url, err, data)
		}
	}
	return resp, parsed
}

// recordingEmbedder is the voiceid.Embedder seam: it records every PCM it
// is asked to embed and can be told to fail (the oracle's FailingVoiceId).
type recordingEmbedder struct {
	mu    sync.Mutex
	calls [][]byte
	fail  bool
}

func (e *recordingEmbedder) embed(pcm []byte) ([]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls = append(e.calls, bytes.Clone(pcm))
	if e.fail {
		return nil, errors.New("embedder choked")
	}
	return []float32{1, 0, 0}, nil
}

func (e *recordingEmbedder) recorded() [][]byte {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.calls)
}

// ---------------------------------------------------------------- health

func TestHealthRequiredShape(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{
		STTMode:      "service_with_fallback",
		STTAvailable: func() bool { return true },
	})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	want := map[string]any{
		"status":     "ok",
		"started_at": startedAtISO,
		"components": map[string]any{
			"udp": "ok", "wakeword": "ok", "stt": "ok", "vad": "ok", "voiceid": "ok",
		},
		"stt_mode":              "service_with_fallback",
		"stt_service_available": true,
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("health body = %v, want %v", body, want)
	}
}

func TestHealthUnreportedComponentsDefaultOK(t *testing.T) {
	// A store with NO component reports at all: all five default to "ok".
	store := events.NewStore(50, 20, startedAt)
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{
		"status":     "ok",
		"started_at": startedAtISO,
		"components": map[string]any{
			"udp": "ok", "wakeword": "ok", "stt": "ok", "vad": "ok", "voiceid": "ok",
		},
		"stt_mode":              "local",
		"stt_service_available": false,
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("health body = %v, want %v", body, want)
	}
}

func TestHealthDegradesWhenComponentDegraded(t *testing.T) {
	store := newStore()
	store.SetComponentStatus("wakeword", "degraded")
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if body["status"] != "degraded" {
		t.Errorf("status = %v, want degraded", body["status"])
	}
}

func TestHealthErrorsWhenComponentError(t *testing.T) {
	store := newStore()
	store.SetComponentStatus("stt", "error")
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (health reports error, it is not itself an error)", resp.StatusCode)
	}
	if body["status"] != "error" {
		t.Errorf("status = %v, want error", body["status"])
	}
	components, _ := body["components"].(map[string]any)
	if components["stt"] != "error" {
		t.Errorf("components.stt = %v, want error", components["stt"])
	}
}

func TestHealthSTTComponentDerivedLiveFromSeam(t *testing.T) {
	// Spec: "probe per utterance; unreachable → status degraded". The boot
	// probe recorded stt "ok" in the store; a POST-BOOT outage must flip the
	// derived component (and the aggregate) at request time, without a
	// restart — components.stt must never contradict stt_service_available.
	var avail atomic.Bool
	avail.Store(true)
	store := newStore() // the boot probe's write: stt "ok"
	srv, _, _ := newHarness(t, Deps{
		Store:        store,
		STTMode:      "service_with_fallback",
		STTAvailable: func() bool { return avail.Load() },
	})

	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	components, _ := body["components"].(map[string]any)
	if components["stt"] != "ok" || body["status"] != "ok" {
		t.Errorf("healthy: components.stt = %v, status = %v, want ok/ok", components["stt"], body["status"])
	}

	// Post-boot outage: the seam flips between requests. Fallback-capable
	// mode → derived "degraded" (local fallback still transcribes), and the
	// aggregate follows — same payload, no restart.
	avail.Store(false)
	_, body = doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	components, _ = body["components"].(map[string]any)
	if components["stt"] != "degraded" {
		t.Errorf("outage (fallback): components.stt = %v, want degraded", components["stt"])
	}
	if body["status"] != "degraded" {
		t.Errorf("outage (fallback): status = %v, want degraded", body["status"])
	}
	if body["stt_service_available"] != false {
		t.Errorf("outage: stt_service_available = %v, want false", body["stt_service_available"])
	}

	// Recovery flips it back without a restart.
	avail.Store(true)
	_, body = doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	components, _ = body["components"].(map[string]any)
	if components["stt"] != "ok" || body["status"] != "ok" {
		t.Errorf("recovery: components.stt = %v, status = %v, want ok/ok", components["stt"], body["status"])
	}
}

func TestHealthSTTDerivedErrorInStrictMode(t *testing.T) {
	// The live derivation uses the SAME mapping Start's boot probe uses:
	// unavailable + non-fallback-capable mode → "error".
	store := newStore()
	srv, _, _ := newHarness(t, Deps{
		Store:        store,
		STTMode:      "service_strict",
		STTAvailable: func() bool { return false },
	})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	components, _ := body["components"].(map[string]any)
	if components["stt"] != "error" {
		t.Errorf("components.stt = %v, want error (strict, unavailable)", components["stt"])
	}
	if body["status"] != "error" {
		t.Errorf("status = %v, want error", body["status"])
	}
}

func TestHealthSTTNilSeamKeepsStoreBehavior(t *testing.T) {
	// With NO STT wired (nil seam) the store stays authoritative — no
	// derivation, no contradiction with the (absent) stt_service_available.
	store := newStore() // stt "ok" from the (hypothetical) boot record
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	components, _ := body["components"].(map[string]any)
	if components["stt"] != "ok" {
		t.Errorf("components.stt = %v, want ok (store value, seam nil)", components["stt"])
	}
	if body["status"] != "ok" {
		t.Errorf("status = %v, want ok", body["status"])
	}
}

func TestHealthErrorBeatsDegraded(t *testing.T) {
	store := newStore()
	store.SetComponentStatus("udp", "error")
	store.SetComponentStatus("wakeword", "degraded")
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if body["status"] != "error" {
		t.Errorf("status = %v, want error (error outranks degraded)", body["status"])
	}
}

func TestHealthSurfacesVADFailure(t *testing.T) {
	// Spec anti-goal: a broken VAD must surface in /api/health, not just
	// the logs — "vad" is a canonical component alongside udp/wakeword/stt.
	store := newStore()
	store.SetComponentStatus("vad", "error")
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if body["status"] != "error" {
		t.Errorf("status = %v, want error", body["status"])
	}
	components, _ := body["components"].(map[string]any)
	if components["vad"] != "error" {
		t.Errorf("components.vad = %v, want error", components["vad"])
	}
}

func TestHealthSurfacesVoiceIDFailure(t *testing.T) {
	// Spec anti-goal: a broken speaker embedder (missing libonnxruntime,
	// corrupted resemblyzer.onnx) must surface in /api/health, not just in
	// the per-utterance detection_error logs — "voiceid" is a canonical
	// component alongside udp/wakeword/stt/vad.
	store := newStore()
	store.SetComponentStatus("voiceid", "error")
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if body["status"] != "error" {
		t.Errorf("status = %v, want error", body["status"])
	}
	components, _ := body["components"].(map[string]any)
	if components["voiceid"] != "error" {
		t.Errorf("components.voiceid = %v, want error", components["voiceid"])
	}
}

func TestHealthVADDefaultsOKWhenUnreported(t *testing.T) {
	// A store with NO reports: vad defaults to "ok" like the other
	// components (the lazy VAD has not been created yet).
	store := events.NewStore(50, 20, startedAt)
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	components, _ := body["components"].(map[string]any)
	if components["vad"] != "ok" {
		t.Errorf("components.vad = %v, want ok (unreported default)", components["vad"])
	}
}

func TestHealthWithoutSTTServiceDefaults(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{}) // no STTMode, no STTAvailable
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/health", "")
	if body["stt_mode"] != "local" {
		t.Errorf("stt_mode = %v, want local", body["stt_mode"])
	}
	if body["stt_service_available"] != false {
		t.Errorf("stt_service_available = %v, want false", body["stt_service_available"])
	}
}

// ---------------------------------------------------------------- devices

func TestDevicesSerializeFullIngressState(t *testing.T) {
	store := newStore()
	level := -12.5
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:           "cam_1",
		SourceKind:         "udp",
		LastSeen:           startedAt,
		AudioLevelDBFS:     &level,
		IngressOK:          true,
		BufferDepthPackets: 7,
	})
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/devices", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{
		"devices": []any{
			map[string]any{
				"device_id":            "cam_1",
				"source_kind":          "udp",
				"last_seen":            startedAtISO,
				"audio_level_dbfs":     -12.5,
				"ingress_ok":           true,
				"buffer_depth_packets": float64(7),
			},
		},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("devices body = %v, want %v", body, want)
	}
}

func TestDevicesEmptyList(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/devices", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{"devices": []any{}}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("devices body = %v, want %v", body, want)
	}
}

func TestDevicesDefaultsNullTrueZero(t *testing.T) {
	// No audio measured yet: audio_level_dbfs is JSON null (not 0), the
	// ingress flag defaults true and the buffer depth 0.
	store := newStore()
	store.UpdateDeviceStatus(events.DeviceStatus{
		DeviceID:       "cam_2",
		SourceKind:     "udp",
		LastSeen:       startedAt,
		AudioLevelDBFS: nil,
		IngressOK:      true,
	})
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/devices", "")
	want := map[string]any{
		"devices": []any{
			map[string]any{
				"device_id":            "cam_2",
				"source_kind":          "udp",
				"last_seen":            startedAtISO,
				"audio_level_dbfs":     nil,
				"ingress_ok":           true,
				"buffer_depth_packets": float64(0),
			},
		},
	}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("devices body = %v, want %v", body, want)
	}
}

// ---------------------------------------------------------------- speakers

func TestSpeakersComeFromVoiceIDService(t *testing.T) {
	emb := &recordingEmbedder{}
	svc := voiceid.New(emb.embed, 0.8)
	name := "Spk A"
	if !svc.Enroll("spk_a", &name) {
		t.Fatal("enroll failed")
	}
	for _, pcm := range [][]byte{samplePCM, sampleB} {
		if ok, err := svc.AddSample("spk_a", pcm); !ok || err != nil {
			t.Fatalf("AddSample: ok=%v err=%v", ok, err)
		}
	}
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/speakers", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	speakers, _ := body["speakers"].([]any)
	if len(speakers) != 1 {
		t.Fatalf("speakers = %v, want exactly one", body["speakers"])
	}
	sp, _ := speakers[0].(map[string]any)
	if sp["speaker_id"] != "spk_a" || sp["name"] != "Spk A" || sp["sample_count"] != float64(2) {
		t.Errorf("speaker entry = %v, want spk_a/Spk A/2", sp)
	}
	// created_at must be offset-free oracle isoformat (never RFC3339-with-offset).
	createdAt, _ := sp["created_at"].(string)
	if strings.Contains(createdAt, "+") || strings.HasSuffix(createdAt, "Z") || !strings.Contains(createdAt, "T") {
		t.Errorf("created_at = %q, want offset-free isoformat like %q", createdAt, startedAtISO)
	}
}

func TestSpeakersEmptyWithoutVoiceID(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/speakers", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{"speakers": []any{}}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("speakers body = %v, want %v", body, want)
	}
}

// ---------------------------------------------------------------- enroll

func TestEnrollMakesRealServiceCalls(t *testing.T) {
	emb := &recordingEmbedder{}
	svc := voiceid.New(emb.embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	name := "Spk A"
	body, _ := json.Marshal(map[string]any{
		"speaker_id": "spk_a",
		"name":       name,
		"samples":    []string{b64encode(samplePCM), b64encode(sampleB)},
	})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body %v)", resp.StatusCode, parsed)
	}
	want := map[string]any{
		"success":      true,
		"speaker_id":   "spk_a",
		"sample_count": float64(2),
	}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("enroll body = %v, want %v", parsed, want)
	}
	// The real service was called with the exact decoded PCM, in order.
	if got := emb.recorded(); !reflect.DeepEqual(got, [][]byte{samplePCM, sampleB}) {
		t.Errorf("embedder calls = %v, want the two decoded samples in order", got)
	}
	// The profile exists with the name and both samples.
	_, list := doJSON(t, http.MethodGet, srv.URL+"/api/speakers", "")
	speakers, _ := list["speakers"].([]any)
	if len(speakers) != 1 {
		t.Fatalf("speakers = %v, want the enrolled profile", list["speakers"])
	}
	sp, _ := speakers[0].(map[string]any)
	if sp["speaker_id"] != "spk_a" || sp["name"] != "Spk A" || sp["sample_count"] != float64(2) {
		t.Errorf("speaker entry = %v, want spk_a/Spk A/2", sp)
	}
}

func TestEnrollWithoutSamplesOnlyEnrolls(t *testing.T) {
	emb := &recordingEmbedder{}
	svc := voiceid.New(emb.embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id": "spk_b"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (body %v)", resp.StatusCode, parsed)
	}
	if parsed["sample_count"] != float64(0) {
		t.Errorf("sample_count = %v, want 0", parsed["sample_count"])
	}
	if parsed["success"] != true || parsed["speaker_id"] != "spk_b" {
		t.Errorf("body = %v, want success/spk_b", parsed)
	}
	if len(emb.recorded()) != 0 {
		t.Errorf("embedder called %d times, want 0", len(emb.recorded()))
	}
}

func TestEnrollDuplicateReturns409(t *testing.T) {
	svc := voiceid.New((&recordingEmbedder{}).embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	first, _ := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id": "spk_a"}`)
	if first.StatusCode != http.StatusOK {
		t.Fatalf("first enroll status = %d, want 200", first.StatusCode)
	}
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id": "spk_a"}`)
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("status = %d, want 409", resp.StatusCode)
	}
	// Exact oracle string: Python repr() uses single quotes.
	want := map[string]any{"error": "speaker 'spk_a' already enrolled"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

func TestEnrollMissingSpeakerIDReturns422(t *testing.T) {
	svc := voiceid.New((&recordingEmbedder{}).embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"name": "No ID"}`)
	if resp.StatusCode != http.StatusUnprocessableEntity {
		t.Fatalf("status = %d, want 422", resp.StatusCode)
	}
	want := map[string]any{"error": "speaker_id is required"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

func TestEnrollInvalidJSONReturns422(t *testing.T) {
	svc := voiceid.New((&recordingEmbedder{}).embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id":`)
	if resp.StatusCode != http.StatusUnprocessableEntity {
		t.Fatalf("status = %d, want 422", resp.StatusCode)
	}
	want := map[string]any{"error": "invalid JSON body"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// TestEnrollOverCapReturns413 pins final-review M3: the enroll body is
// size-capped (maxEnrollBodyBytes) so an oversized request cannot drive
// unbounded decoding; the cap breach surfaces as 413 "request body too
// large" — distinct from the pinned 422 invalid-JSON envelope, which the
// TestEnrollInvalidJSONReturns422 above keeps proving for in-cap bodies.
func TestEnrollOverCapReturns413(t *testing.T) {
	old := maxEnrollBodyBytes
	maxEnrollBodyBytes = 128 // shrink the cap so the test is instant
	t.Cleanup(func() { maxEnrollBodyBytes = old })

	svc := voiceid.New((&recordingEmbedder{}).embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})

	body := `{"speaker_id": "spk_big", "samples": ["` + strings.Repeat("A", 200) + `"]}`
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", body)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("status = %d, want 413", resp.StatusCode)
	}
	want := map[string]any{"error": "request body too large"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

func TestEnrollInvalidBase64Returns400(t *testing.T) {
	emb := &recordingEmbedder{}
	svc := voiceid.New(emb.embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	body, _ := json.Marshal(map[string]any{
		"speaker_id": "spk_a",
		"samples":    []string{"!!!not base64!!!"},
	})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
	want := map[string]any{"error": "sample is not valid base64"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
	if len(emb.recorded()) != 0 {
		t.Errorf("embedder called %d times, want 0", len(emb.recorded()))
	}
}

func TestEnrollEmptySampleReturns400WithoutEnrolling(t *testing.T) {
	// A sample that decodes to empty audio must not create a profile — an
	// un-embeddable zero-sample profile is permanently stuck (future enrolls
	// 409, identification skips it).
	emb := &recordingEmbedder{}
	svc := voiceid.New(emb.embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	body, _ := json.Marshal(map[string]any{
		"speaker_id": "spk_a",
		"samples":    []string{b64encode(nil)},
	})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", resp.StatusCode)
	}
	want := map[string]any{"error": "sample decodes to empty audio"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
	if len(emb.recorded()) != 0 {
		t.Errorf("embedder called %d times, want 0", len(emb.recorded()))
	}
	// NO profile was created.
	_, list := doJSON(t, http.MethodGet, srv.URL+"/api/speakers", "")
	if !reflect.DeepEqual(list, map[string]any{"speakers": []any{}}) {
		t.Errorf("speakers = %v, want empty (no profile created)", list["speakers"])
	}
}

func TestEnrollSampleFailureRollsBackProfile(t *testing.T) {
	// If embedding fails mid-enrollment, the half-created profile must be
	// removed so the client can retry.
	emb := &recordingEmbedder{fail: true}
	svc := voiceid.New(emb.embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	body, _ := json.Marshal(map[string]any{
		"speaker_id": "spk_a",
		"samples":    []string{b64encode(samplePCM)},
	})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", resp.StatusCode)
	}
	want := map[string]any{"error": "enrollment failed; profile rolled back"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
	// Rollback asserted via the service's observable state: the profile is
	// gone, so a retry with a healthy embedder can succeed.
	_, list := doJSON(t, http.MethodGet, srv.URL+"/api/speakers", "")
	if !reflect.DeepEqual(list, map[string]any{"speakers": []any{}}) {
		t.Errorf("speakers = %v, want empty (profile rolled back)", list["speakers"])
	}
	emb.mu.Lock()
	emb.fail = false
	emb.mu.Unlock()
	retry, _ := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if retry.StatusCode != http.StatusOK {
		t.Errorf("retry after rollback status = %d, want 200", retry.StatusCode)
	}
}

func TestEnrollWithoutVoiceIDReturns503(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{}) // VoiceID nil
	// 503 is checked FIRST — even before body decoding.
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id":`)
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("invalid-JSON status = %d, want 503 (nil VoiceID checked first)", resp.StatusCode)
	}
	want := map[string]any{"error": "speaker enrollment unavailable"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
	// Also 503 (not 422) when the body decodes but speaker_id is missing.
	resp2, _ := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"name": "x"}`)
	if resp2.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("missing-id status = %d, want 503", resp2.StatusCode)
	}
}

func TestEnrollBase64CheckedBeforeDuplicate(t *testing.T) {
	// Check order: bad base64 (400) outranks the duplicate conflict (409).
	svc := voiceid.New((&recordingEmbedder{}).embed, 0.8)
	srv, _, _ := newHarness(t, Deps{VoiceID: svc})
	first, _ := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", `{"speaker_id": "spk_a"}`)
	if first.StatusCode != http.StatusOK {
		t.Fatalf("first enroll status = %d, want 200", first.StatusCode)
	}
	body, _ := json.Marshal(map[string]any{
		"speaker_id": "spk_a",
		"samples":    []string{"!!!not base64!!!"},
	})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/enroll", string(body))
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400 (base64 checked before duplicate)", resp.StatusCode)
	}
	want := map[string]any{"error": "sample is not valid base64"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// ---------------------------------------------------------------- history

// ptrOf is the pointer-helper for the nullable Event fields.
func ptrOf[T any](v T) *T { return &v }

// oracleEvent mirrors the Python contract test's _full_event(index): the
// index=1 variant carries a location and is a wakeword_detected event.
func oracleEvent(index int) events.Event {
	phrase := "Hey Jarvis"
	var speaker *string
	var conf *float64
	var transcription *string
	if index%2 == 0 {
		speaker = ptrOf("speaker_a")
		conf = ptrOf(0.88)
		transcription = ptrOf("start monitoring now")
	}
	var location *[3]float64
	if index == 1 {
		location = &[3]float64{1.0, 2.0, 3.0}
	}
	eventType := "speech_detected"
	if index%2 != 0 {
		eventType = "wakeword_detected"
	}
	return events.Event{
		EventType:         eventType,
		Timestamp:         time.Date(2026, 12, 10, 12, index, 0, 0, time.UTC),
		DeviceID:          fmt.Sprintf("cam_%d", index),
		WakewordPhrase:    &phrase,
		WakewordScores:    []float64{0.5 + float64(index)/100},
		SpeakerID:         speaker,
		SpeakerConfidence: conf,
		Transcription:     transcription,
		Location:          location,
		Metadata:          map[string]any{"index": index},
	}
}

func TestHistorySerializesFullEventFields(t *testing.T) {
	store := newStore()
	store.AddEvent(oracleEvent(1)) // the one with location set
	srv, _, _ := newHarness(t, Deps{Store: store})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	eventsList, _ := body["events"].([]any)
	if len(eventsList) != 1 {
		t.Fatalf("events = %v, want exactly one", body["events"])
	}
	want := map[string]any{
		"event_type":         "wakeword_detected",
		"timestamp":          "2026-12-10T12:01:00",
		"device_id":          "cam_1",
		"wakeword_phrase":    "Hey Jarvis",
		"wakeword_scores":    []any{0.51},
		"speaker_id":         nil,
		"speaker_confidence": nil,
		"transcription":      nil,
		"position_share":     nil,
		"location":           []any{1.0, 2.0, 3.0},
		"error":              nil,
		"metadata":           map[string]any{"index": float64(1)},
	}
	got, _ := eventsList[0].(map[string]any)
	if !reflect.DeepEqual(got, want) {
		t.Errorf("event = %v,\nwant %v", got, want)
	}
}

func TestHistoryNewestFirstAndHonorsLimit(t *testing.T) {
	store := newStore()
	for index := range 3 {
		store.AddEvent(oracleEvent(index))
	}
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history?limit=2", "")
	eventsList, _ := body["events"].([]any)
	if len(eventsList) != 2 {
		t.Fatalf("events = %v, want 2", body["events"])
	}
	first, _ := eventsList[0].(map[string]any)
	second, _ := eventsList[1].(map[string]any)
	// newest first: the last-added event (index 2) leads
	if first["device_id"] != "cam_2" || second["device_id"] != "cam_1" {
		t.Errorf("order = %v, %v, want cam_2 then cam_1", first["device_id"], second["device_id"])
	}
}

func TestHistoryLimitZeroReturnsAllNewestFirst(t *testing.T) {
	// Python list[-0:] is the whole list: limit=0 → ALL events newest-first.
	store := newStore()
	for index := range 3 {
		store.AddEvent(oracleEvent(index))
	}
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history?limit=0", "")
	eventsList, _ := body["events"].([]any)
	if len(eventsList) != 3 {
		t.Fatalf("events = %v, want all 3", body["events"])
	}
	for i, want := range []string{"cam_2", "cam_1", "cam_0"} {
		e, _ := eventsList[i].(map[string]any)
		if e["device_id"] != want {
			t.Errorf("events[%d].device_id = %v, want %v", i, e["device_id"], want)
		}
	}
}

func TestHistoryNegativeLimitDropsOldest(t *testing.T) {
	// Python negative-limit semantics: limit=-1 drops the first (oldest)
	// event, leaving the rest newest-first.
	store := newStore()
	for index := range 3 {
		store.AddEvent(oracleEvent(index))
	}
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history?limit=-1", "")
	eventsList, _ := body["events"].([]any)
	if len(eventsList) != 2 {
		t.Fatalf("events = %v, want 2 (limit=-1 drops the oldest)", body["events"])
	}
	first, _ := eventsList[0].(map[string]any)
	second, _ := eventsList[1].(map[string]any)
	if first["device_id"] != "cam_2" || second["device_id"] != "cam_1" {
		t.Errorf("order = %v, %v, want cam_2 then cam_1", first["device_id"], second["device_id"])
	}
}

func TestHistoryNonIntLimitReturns422(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	resp, parsed := doJSON(t, http.MethodGet, srv.URL+"/api/events/history?limit=abc", "")
	if resp.StatusCode != http.StatusUnprocessableEntity {
		t.Fatalf("status = %d, want 422", resp.StatusCode)
	}
	if _, ok := parsed["error"].(string); !ok || parsed["error"] == "" {
		t.Errorf("body = %v, want a non-empty error string", parsed)
	}
}

func TestHistoryEmpty(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	resp, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{"events": []any{}}
	if !reflect.DeepEqual(body, want) {
		t.Errorf("history body = %v, want %v", body, want)
	}
}

func TestHistoryDefaultLimitIs50(t *testing.T) {
	// A store holding MORE than the default limit: no ?limit → newest 50.
	// Device ids are unique (not oracleEvent's cam_<index%2> cycling pattern)
	// so the ordering past the cut is observable.
	store := events.NewStore(60, 20, startedAt)
	for index := range 60 {
		e := oracleEvent(index)
		e.DeviceID = fmt.Sprintf("cam_%d", index)
		store.AddEvent(e)
	}
	srv, _, _ := newHarness(t, Deps{Store: store})
	_, body := doJSON(t, http.MethodGet, srv.URL+"/api/events/history", "")
	eventsList, _ := body["events"].([]any)
	if len(eventsList) != 50 {
		t.Fatalf("events = %d, want the default limit 50", len(eventsList))
	}
	first, _ := eventsList[0].(map[string]any)
	last, _ := eventsList[49].(map[string]any)
	if first["device_id"] != "cam_59" || last["device_id"] != "cam_10" {
		t.Errorf("first/last = %v/%v, want cam_59/cam_10", first["device_id"], last["device_id"])
	}
}

// ---------------------------------------------------------------- routing

func TestUnknownPathReturns404JSON(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{})
	for _, path := range []string{"/api/nope", "/", "/ws/other"} {
		resp, parsed := doJSON(t, http.MethodGet, srv.URL+path, "")
		if resp.StatusCode != http.StatusNotFound {
			t.Errorf("GET %s status = %d, want 404", path, resp.StatusCode)
			continue
		}
		want := map[string]any{"error": "not found"}
		if !reflect.DeepEqual(parsed, want) {
			t.Errorf("GET %s body = %v, want %v", path, parsed, want)
		}
	}
}

func TestLLMRouteMountedWhenWired(t *testing.T) {
	// The relay records what it saw through a channel (synchronized handoff
	// from the server goroutine to the test goroutine).
	type llmCall struct{ method, path string }
	calls := make(chan llmCall, 1)
	llm := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls <- llmCall{method: r.Method, path: r.URL.Path}
		w.WriteHeader(http.StatusOK)
	})
	srv, _, _ := newHarness(t, Deps{LLM: llm})
	resp, _ := doJSON(t, http.MethodPost, srv.URL+"/api/llm/chat", `{"text": "hi"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST status = %d, want 200 from the mounted relay", resp.StatusCode)
	}
	select {
	case got := <-calls:
		if got.method != http.MethodPost || got.path != "/api/llm/chat" {
			t.Errorf("relay saw %s %s, want POST /api/llm/chat", got.method, got.path)
		}
	default:
		t.Error("the mounted relay was never called")
	}
	// Mounted POST-only: a GET to the same path must not reach the relay.
	resp2, _ := doJSON(t, http.MethodGet, srv.URL+"/api/llm/chat", "")
	if resp2.StatusCode == http.StatusOK {
		t.Errorf("GET /api/llm/chat reached the relay (status 200), want it POST-only")
	}
	select {
	case got := <-calls:
		t.Errorf("relay was called by a GET (%s %s), want it POST-only", got.method, got.path)
	default:
	}
}

func TestLLMRouteAbsentWhenNil(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{}) // LLM nil → route absent
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/llm/chat", `{"text": "hi"}`)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404 (route absent when LLM is nil)", resp.StatusCode)
	}
	want := map[string]any{"error": "not found"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// ---------------------------------------------------------------- telemetry

// TestTelemetryRouteAbsentWhenNil pins the nil-seam discipline: a nil
// Deps.Telemetry means the route is ABSENT — the same JSON 404 the
// LLM-nil state produces (streaming off → no telemetry endpoint).
func TestTelemetryRouteAbsentWhenNil(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{}) // Telemetry nil → route absent
	resp, parsed := doJSON(t, http.MethodGet, srv.URL+"/api/telemetry", "")
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404 (route absent when Telemetry is nil)", resp.StatusCode)
	}
	want := map[string]any{"error": "not found"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// doRaw performs a request and returns the status, Content-Type and the
// RAW body (no JSON decode) — used to pin exact null discipline.
func doRaw(t *testing.T, method, url string) (int, string, string) {
	t.Helper()
	req, err := http.NewRequest(method, url, nil)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return resp.StatusCode, resp.Header.Get("Content-Type"), string(data)
}

// TestTelemetryRouteServesSnapshot pins the wired shape: HTTP 200,
// application/json, records NEWEST-first, aggregates keyed by mode, and
// every Record field name exactly as Task 4's struct tags.
func TestTelemetryRouteServesSnapshot(t *testing.T) {
	rec := telemetry.NewRecorder()
	t0 := startedAt

	// Exchange 1: a completed batch exchange with a terminal reply.
	r1 := rec.Begin("batch", "vox-desk", t0)
	rec.MarkFirstLocked(r1, t0.Add(300*time.Millisecond))
	rec.MarkFirstSend(r1, t0.Add(900*time.Millisecond), 42)
	rec.Incr(r1, "runs")
	rec.Incr(r1, "sends")
	rec.MarkFinalized(r1, t0.Add(1000*time.Millisecond))
	rec.MarkOutput(r1, t0.Add(2500*time.Millisecond))
	rec.Finish(r1, "completed")

	// Exchange 2 (newest): an abandoned steer exchange, never answered.
	r2 := rec.Begin("steer", "vox-desk", t0.Add(10*time.Second))
	rec.Incr(r2, "runs")
	rec.Incr(r2, "steers")
	rec.Finish(r2, "abandoned")

	srv, _, _ := newHarness(t, Deps{Telemetry: func() telemetry.Snapshot { return rec.Snapshot() }})
	status, ct, body := doRaw(t, http.MethodGet, srv.URL+"/api/telemetry")
	if status != http.StatusOK {
		t.Fatalf("status = %d, want 200", status)
	}
	if ct != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}

	var snap struct {
		Records    []map[string]any          `json:"records"`
		Aggregates map[string]map[string]any `json:"aggregates"`
	}
	if err := json.Unmarshal([]byte(body), &snap); err != nil {
		t.Fatalf("body is not JSON: %v (body %q)", err, body)
	}
	if len(snap.Records) != 2 {
		t.Fatalf("len(records) = %d, want 2", len(snap.Records))
	}
	// Newest first: the steer exchange (finished later) leads.
	newest, oldest := snap.Records[0], snap.Records[1]
	if newest["mode"] != "steer" || newest["outcome"] != "abandoned" {
		t.Errorf("records[0] = %v, want the steer/abandoned exchange", newest)
	}
	if oldest["mode"] != "batch" || oldest["outcome"] != "completed" {
		t.Errorf("records[1] = %v, want the batch/completed exchange", oldest)
	}
	// Exact Task-4 field names + values on the completed record.
	if got := oldest["started_at"]; got != "2026-12-10T12:00:00Z" {
		t.Errorf("started_at = %v, want RFC3339 of the Begin time", got)
	}
	for key, want := range map[string]any{
		"device":             "vox-desk",
		"first_locked_ms":    float64(300),
		"first_send_ms":      float64(900),
		"first_output_ms":    float64(2500),
		"total_latency_ms":   float64(1500),
		"runs":               float64(1),
		"steers":             float64(0),
		"corrections":        float64(0),
		"sends":              float64(1),
		"approx_input_chars": float64(42),
		"drops":              float64(0),
	} {
		if got := oldest[key]; got != want {
			t.Errorf("records[1][%q] = %v, want %v", key, got, want)
		}
	}
	// The unanswered exchange keeps the -1 "never" sentinels.
	if got := newest["first_output_ms"]; got != float64(-1) {
		t.Errorf("records[0][first_output_ms] = %v, want -1", got)
	}
	if got := newest["total_latency_ms"]; got != float64(-1) {
		t.Errorf("records[0][total_latency_ms] = %v, want -1", got)
	}

	// Aggregates: keyed by mode, only the modes seen.
	if len(snap.Aggregates) != 2 {
		t.Fatalf("len(aggregates) = %d, want 2 (batch + steer)", len(snap.Aggregates))
	}
	batch := snap.Aggregates["batch"]
	if batch == nil {
		t.Fatalf("aggregates missing the \"batch\" mode: %v", snap.Aggregates)
	}
	for key, want := range map[string]any{
		"count":                   float64(1),
		"mean_total_latency_ms":   float64(1500),
		"mean_first_output_ms":    float64(2500),
		"mean_steers":             float64(0),
		"mean_approx_input_chars": float64(42),
	} {
		if got := batch[key]; got != want {
			t.Errorf("aggregates.batch[%q] = %v, want %v", key, got, want)
		}
	}
	steer := snap.Aggregates["steer"]
	if steer == nil || steer["count"] != float64(1) {
		t.Errorf("aggregates[\"steer\"] = %v, want count 1", steer)
	}
}

// TestTelemetryEmptyRecorderIsNotNull pins the events-contract null
// discipline on the endpoint: an empty recorder marshals to
// {"records":[],"aggregates":{}} — never null arrays/maps.
func TestTelemetryEmptyRecorderIsNotNull(t *testing.T) {
	rec := telemetry.NewRecorder()
	srv, _, _ := newHarness(t, Deps{Telemetry: func() telemetry.Snapshot { return rec.Snapshot() }})
	status, _, body := doRaw(t, http.MethodGet, srv.URL+"/api/telemetry")
	if status != http.StatusOK {
		t.Fatalf("status = %d, want 200", status)
	}
	if want := `{"records":[],"aggregates":{}}`; body != want {
		t.Errorf("body = %s, want %s (never null)", body, want)
	}
}

// ---------------------------------------------------------------- diagnostics

// TestDiagnosticsRouteAbsentWhenNil pins the nil-seam discipline: a nil
// Deps.Diagnostics means the route is ABSENT — the same JSON 404 the
// Telemetry-nil state produces.
func TestDiagnosticsRouteAbsentWhenNil(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{}) // Diagnostics nil → route absent
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/diagnostics/write", "")
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("status = %d, want 404 (route absent when Diagnostics is nil)", resp.StatusCode)
	}
	want := map[string]any{"error": "not found"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// TestDiagnosticsRouteWritesBundle pins the 200 shape: {"dir","files"}.
func TestDiagnosticsRouteWritesBundle(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{Diagnostics: func() (diagnostics.Result, error) {
		return diagnostics.Result{
			Dir:   "/repo/diagnostics/20261216-142233Z-session",
			Files: []string{"events.json", "manifest.json"},
		}, nil
	}})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/diagnostics/write", "")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	want := map[string]any{
		"dir":   "/repo/diagnostics/20261216-142233Z-session",
		"files": []any{"events.json", "manifest.json"},
	}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}

// TestDiagnosticsRouteWriteFailure pins the 500 shape: the writer's
// body-free error rides the standard {"error": ...} envelope.
func TestDiagnosticsRouteWriteFailure(t *testing.T) {
	srv, _, _ := newHarness(t, Deps{Diagnostics: func() (diagnostics.Result, error) {
		return diagnostics.Result{}, errors.New("create bundle dir: permission denied")
	}})
	resp, parsed := doJSON(t, http.MethodPost, srv.URL+"/api/diagnostics/write", "")
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("status = %d, want 500", resp.StatusCode)
	}
	want := map[string]any{"error": "diagnostics write failed: create bundle dir: permission denied"}
	if !reflect.DeepEqual(parsed, want) {
		t.Errorf("body = %v, want %v", parsed, want)
	}
}
