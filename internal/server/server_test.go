package server

// Server assembly tests mirror tests/unit/test_main_entrypoint.py: Build
// wires every component without binding sockets or loading models, Start
// reports component statuses in the Python order, the microphone can never
// kill the server (Review Focus #2), and Shutdown stops components in the
// oracle's finally order. No network beyond 127.0.0.1/loopback, no real
// PortAudio (the newMic seam injects fakes), no LAN services.

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/audio"
	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/stt"
	"audioserver/internal/stt/mockserver"
)

// ---------------------------------------------------------------- harness

// silenceLogs routes the default slog output into a throwaway buffer for the
// test's lifetime — Start logs INFO on UDP bind and ERROR on microphone
// failures, and test output must stay pristine.
func silenceLogs(t *testing.T) {
	t.Helper()
	prev := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&bytes.Buffer{}, nil)))
	t.Cleanup(func() { slog.SetDefault(prev) })
}

// testConfig is the loopback-only base config: UDP on an ephemeral port
// (never bound unless Start runs), the API never actually served, microphone
// disabled, and the STT base URL pointing at a closed loopback port.
func testConfig() *config.Config {
	cfg := config.Defaults()
	cfg.UDP.Host = "127.0.0.1"
	cfg.UDP.Port = 0
	cfg.API.Host = "127.0.0.1"
	cfg.API.Port = 0
	cfg.Microphone.Enabled = false
	cfg.STT.Mode = "mock"
	cfg.STT.ServiceBaseURL = "http://127.0.0.1:1"
	cfg.STT.ProbeTimeoutSeconds = 0.2
	return cfg
}

// newServer builds a Server over testConfig (with optional mutations) and
// registers Shutdown at cleanup. Logs are silenced.
func newServer(t *testing.T, mutate func(*config.Config)) *Server {
	t.Helper()
	silenceLogs(t)
	cfg := testConfig()
	if mutate != nil {
		mutate(cfg)
	}
	srv, err := Build(cfg)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	t.Cleanup(srv.Shutdown)
	return srv
}

// getJSON serves the router on a loopback httptest server and decodes one
// JSON response.
func getJSON(t *testing.T, srv *Server, path string) (int, map[string]any) {
	t.Helper()
	ts := httptest.NewServer(srv.HTTP.Handler)
	t.Cleanup(ts.Close)
	resp, err := ts.Client().Get(ts.URL + path)
	if err != nil {
		t.Fatalf("GET %s: %v", path, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		t.Fatalf("decode %s: %v (body %q)", path, err, body)
	}
	return resp.StatusCode, decoded
}

// postJSON is getJSON for the POST routes (method-mismatched requests get
// the contract's JSON 404 from the catch-all).
func postJSON(t *testing.T, srv *Server, path string) (int, map[string]any) {
	t.Helper()
	ts := httptest.NewServer(srv.HTTP.Handler)
	t.Cleanup(ts.Close)
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost,
		ts.URL+path, strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(body, &decoded); err != nil {
		t.Fatalf("decode %s: %v (body %q)", path, err, body)
	}
	return resp.StatusCode, decoded
}

// ---------------------------------------------------------------- Build

// Mirrors test_wires_components_from_config: every component is assembled
// from config, nothing is bound, and health reports the pre-probe state.
func TestBuild_WiresComponentsFromConfig(t *testing.T) {
	srv := newServer(t, func(cfg *config.Config) { cfg.STT.Mode = "mock" })

	if srv.Cfg == nil || srv.Store == nil || srv.Bus == nil || srv.Ingestion == nil ||
		srv.UDP == nil || srv.Orch == nil || srv.Mon == nil || srv.HTTP == nil {
		t.Fatal("Build left a component nil")
	}
	if srv.MicEnabled {
		t.Error("MicEnabled = true, want false (config disabled)")
	}
	if got := srv.UDP.BoundPort(); got != 0 {
		t.Errorf("Build bound UDP on port %d; Build must not touch sockets", got)
	}
	wantAddr := fmt.Sprintf("%s:%d", srv.Cfg.API.Host, srv.Cfg.API.Port)
	if srv.HTTP.Addr != wantAddr {
		t.Errorf("HTTP.Addr = %q, want %q", srv.HTTP.Addr, wantAddr)
	}

	status, body := getJSON(t, srv, "/api/health")
	if status != 200 {
		t.Fatalf("health status = %d, want 200", status)
	}
	if body["stt_mode"] != "mock" {
		t.Errorf("stt_mode = %v, want mock", body["stt_mode"])
	}
	if body["stt_service_available"] != false {
		t.Errorf("stt_service_available = %v, want false (not probed yet)",
			body["stt_service_available"])
	}
	// /api/health DERIVES components.stt from the live availability seam at
	// request time (shared stt.ComponentStatus mapping): before Start's
	// probe the cached status is unavailable and mock mode is not
	// fallback-capable → derived "error" and aggregate "error". Production
	// never observes this state — main.go serves HTTP only after Start —
	// the derivation exists so a POST-BOOT outage can't leave the payload
	// frozen at the boot probe's value.
	components, _ := body["components"].(map[string]any)
	if len(components) != 5 || components["udp"] != "ok" ||
		components["wakeword"] != "ok" || components["stt"] != "error" ||
		components["vad"] != "ok" || components["voiceid"] != "ok" {
		t.Errorf("components = %v, want udp/wakeword/vad/voiceid ok and stt error (live derivation, pre-probe)", components)
	}
	if body["status"] != "error" {
		t.Errorf("health status = %v, want error (stt derives error pre-probe)", body["status"])
	}
}

// Mirrors test_custom_values_flow_through: config scalars reach the wired
// components (VoiceID threshold and the store's bounded history observe
// them; the HTTP addr observes api.*).
func TestBuild_CustomValuesFlowThrough(t *testing.T) {
	// Point the speaker model at an existing temp file so VoiceID wires
	// (the embedder is lazy — no ONNX load).
	dir := t.TempDir()
	speaker := filepath.Join(dir, "speaker.onnx")
	if err := os.WriteFile(speaker, []byte("not really onnx"), 0o600); err != nil {
		t.Fatal(err)
	}
	oldSpeaker := speakerModelPath
	speakerModelPath = speaker
	t.Cleanup(func() { speakerModelPath = oldSpeaker })

	srv := newServer(t, func(cfg *config.Config) {
		cfg.Wakeword.Threshold = 0.42
		cfg.Wakeword.CooldownSeconds = 1.5
		cfg.SpeakerID.AcceptThreshold = 0.9
		cfg.State.RecentEventsMax = 7
		cfg.API.Host = "127.0.0.1"
		cfg.API.Port = 18324
	})

	if srv.vid == nil {
		t.Fatal("VoiceID not wired despite the speaker model being present")
	}
	if got := srv.vid.AcceptThreshold(); got != 0.9 {
		t.Errorf("accept threshold = %v, want 0.9", got)
	}
	if srv.HTTP.Addr != "127.0.0.1:18324" {
		t.Errorf("HTTP.Addr = %q, want 127.0.0.1:18324", srv.HTTP.Addr)
	}

	// state.recent_events_max bounds the store's history.
	for i := range 10 {
		srv.Store.AddEvent(events.Event{EventType: fmt.Sprintf("e%d", i)})
	}
	if got := len(srv.Store.RecentEventsNewestFirst(0)); got != 7 {
		t.Errorf("history holds %d events, want 7 (recent_events_max)", got)
	}
}

// An invalid wakeword threshold must fail Build (validation flows through
// the real wakeword constructor).
func TestBuild_RejectsInvalidWakewordThreshold(t *testing.T) {
	silenceLogs(t)
	cfg := testConfig()
	cfg.Wakeword.Threshold = 0 // must be in (0,1]
	if _, err := Build(cfg); err == nil {
		t.Fatal("Build with threshold 0 succeeded; want an error")
	}
}

// VoiceID is nil unless the speaker model file is present; /api/enroll is
// then 503 "speaker enrollment unavailable".
func TestBuild_VoiceIDNilWhenModelAbsent(t *testing.T) {
	oldSpeaker := speakerModelPath
	speakerModelPath = filepath.Join(t.TempDir(), "missing.onnx")
	t.Cleanup(func() { speakerModelPath = oldSpeaker })

	srv := newServer(t, nil)
	if srv.vid != nil {
		t.Error("VoiceID wired despite the speaker model being absent")
	}
	status, body := postJSON(t, srv, "/api/enroll")
	if status != 503 {
		t.Errorf("enroll status = %d, want 503", status)
	}
	if body["error"] != "speaker enrollment unavailable" {
		t.Errorf("enroll error = %v, want 'speaker enrollment unavailable'", body["error"])
	}
}

// Build never dials the network: with a listening-but-unreferenced TCP
// server as the STT base URL, Build + a health request must not accept a
// single connection (the STT probe is lazy — Start owns it).
func TestBuild_NeverDials(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	accepted := make(chan struct{}, 8)
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			conn.Close()
			accepted <- struct{}{}
		}
	}()
	t.Cleanup(func() { ln.Close() })

	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = "service_strict"
		cfg.STT.ServiceBaseURL = "http://" + ln.Addr().String()
	})

	_, body := getJSON(t, srv, "/api/health")
	if body["stt_service_available"] != false {
		t.Error("health probed STT during a plain request; want the cached false")
	}

	time.Sleep(50 * time.Millisecond)
	select {
	case <-accepted:
		t.Fatal("Build (or health) dialed the STT base URL; Build must not touch the network")
	default:
	}
}

// ---------------------------------------------------------------- Start

// Mirrors test_start_reports_component_status_and_binds_udp: with a real
// (loopback) STT mock answering the probe, every component reports ok and
// UDP binds.
func TestStart_ReportsComponentStatusAndBindsUDP(t *testing.T) {
	ms := mockserver.New("mock transcript")
	t.Cleanup(ms.Close)

	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = "service_with_fallback"
		cfg.STT.ServiceBaseURL = ms.URL
	})
	if err := srv.Start(false); err != nil {
		t.Fatalf("Start: %v", err)
	}

	components := srv.Store.ComponentStatus()
	for _, name := range []string{"stt", "wakeword", "udp"} {
		if components[name] != "ok" {
			t.Errorf("component %q = %q, want ok", name, components[name])
		}
	}
	if srv.UDP.BoundPort() == 0 {
		t.Error("UDP did not bind (BoundPort == 0)")
	}

	status, body := getJSON(t, srv, "/api/health")
	if status != 200 || body["status"] != "ok" {
		t.Errorf("health = %d %v, want 200 ok", status, body["status"])
	}
	if body["stt_service_available"] != true {
		t.Errorf("stt_service_available = %v, want true after the probe", body["stt_service_available"])
	}
	if body["stt_mode"] != "service_with_fallback" {
		t.Errorf("stt_mode = %v, want service_with_fallback", body["stt_mode"])
	}
}

// A UDP bind failure is fatal, and the runbook anticipates a stale process
// holding the port — the error must WRAP the underlying cause so the owner
// sees "address already in use" instead of a bare "failed to bind UDP".
func TestStart_UDPBindFailureWrapsCause(t *testing.T) {
	// Pre-bind a loopback UDP port so the server's bind deterministically
	// fails with EADDRINUSE.
	ln, err := net.ListenPacket("udp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() }) // LIFO: runs AFTER srv.Shutdown (registered later)

	srv := newServer(t, func(cfg *config.Config) {
		cfg.UDP.Host = "127.0.0.1"
		cfg.UDP.Port = ln.LocalAddr().(*net.UDPAddr).Port
	})
	err = srv.Start(false)
	if err == nil {
		t.Fatal("Start succeeded while the UDP port is held; want a bind failure")
	}
	if !strings.Contains(err.Error(), "address already in use") {
		t.Errorf("Start error = %v, want it to carry the wrapped cause 'address already in use'", err)
	}
}

// The component-status mapping from the probe result, via the probeSTT
// seam: ok when available; degraded only in fallback mode; error otherwise.
func TestStart_STTProbeStatusMapping(t *testing.T) {
	cases := []struct {
		name      string
		available bool
		mode      string
		want      string
	}{
		{"strict_available", true, stt.ModeStrict, "ok"},
		{"strict_unavailable", false, stt.ModeStrict, "error"},
		{"fallback_available", true, stt.ModeFallback, "ok"},
		{"fallback_unavailable", false, stt.ModeFallback, "degraded"},
		{"mock_unavailable", false, stt.ModeMock, "error"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := newServer(t, func(cfg *config.Config) { cfg.STT.Mode = tc.mode })
			srv.probeSTT = func() (stt.ServiceStatus, error) {
				return stt.ServiceStatus{Available: tc.available, Mode: tc.mode}, nil
			}
			if err := srv.Start(false); err != nil {
				t.Fatalf("Start: %v", err)
			}
			if got := srv.Store.ComponentStatus()["stt"]; got != tc.want {
				t.Errorf("stt component = %q, want %q", got, tc.want)
			}
		})
	}
}

// Mirrors test_start_reports_stt_error_when_probe_fails and
// test_fallback_mode_probe_failure_is_degraded_not_error with a REAL probe
// against a closed loopback port.
func TestStart_RealProbeFailure(t *testing.T) {
	for _, tc := range []struct{ mode, want string }{
		{stt.ModeStrict, "error"},
		{stt.ModeFallback, "degraded"},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			srv := newServer(t, func(cfg *config.Config) {
				cfg.STT.Mode = tc.mode
				cfg.STT.ServiceBaseURL = "http://127.0.0.1:1" // nothing listens
				cfg.STT.ProbeTimeoutSeconds = 0.2
			})
			if err := srv.Start(false); err != nil {
				t.Fatalf("Start: %v", err)
			}
			if got := srv.Store.ComponentStatus()["stt"]; got != tc.want {
				t.Errorf("stt component = %q, want %q", got, tc.want)
			}
		})
	}
}

// Mirrors test_udp_ingestion_wired_to_orchestrator end to end: a UDP
// datagram reaches the orchestrator and lands in the store as a device
// status (the 100-byte payload never completes a wakeword window, so no
// model loads).
func TestUDPIngestionWiredToOrchestrator(t *testing.T) {
	srv := newServer(t, nil)
	if err := srv.Start(false); err != nil {
		t.Fatalf("Start: %v", err)
	}
	port := srv.UDP.BoundPort()
	if port == 0 {
		t.Fatal("UDP did not bind")
	}

	conn, err := net.DialUDP("udp", nil, &net.UDPAddr{IP: net.IPv4(127, 0, 0, 1), Port: port})
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := conn.Write(make([]byte, 100)); err != nil {
		t.Fatal(err)
	}
	senderPort := conn.LocalAddr().(*net.UDPAddr).Port
	wantDevice := fmt.Sprintf("udp:127.0.0.1:%d", senderPort)

	deadline := time.Now().Add(5 * time.Second)
	for {
		for _, d := range srv.Store.Devices() {
			if d.DeviceID == wantDevice && d.SourceKind == "udp" && d.IngressOK {
				return
			}
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for device %q (devices: %d)", wantDevice, len(srv.Store.Devices()))
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// Mirrors test_no_microphone_adapter_when_disabled.
func TestStart_MicDisabledLeavesNoAdapter(t *testing.T) {
	// A real (loopback) STT mock answers the boot probe so health stays
	// "ok" — this test is about the microphone, not the STT status
	// mapping. /api/health derives components.stt from the LIVE seam, so
	// the cached status the probe records must actually be available
	// (overriding srv.probeSTT would freeze the store only, not the seam).
	ms := mockserver.New("mock transcript")
	t.Cleanup(ms.Close)
	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.ServiceBaseURL = ms.URL
	})
	if err := srv.Start(false); err != nil {
		t.Fatalf("Start: %v", err)
	}
	if srv.Mic != nil {
		t.Error("Microphone adapter wired despite config disabling it")
	}
	if status, body := getJSON(t, srv, "/api/health"); status != 200 || body["status"] != "ok" {
		t.Errorf("health = %d %v, want 200 ok", status, body["status"])
	}
}

// Review Focus #2: a microphone whose Start always fails must NOT kill the
// server. Start succeeds, the restart budget is exhausted (initial open +
// 3 restarts, backoffs 1s/2s/4s), the give-up callback records the
// microphone as ingress-down, and /api/health is unaffected.
func TestStartServer_MicFailureKeepsServerUp(t *testing.T) {
	ms := mockserver.New("mock transcript")
	t.Cleanup(ms.Close)

	srv := newServer(t, func(cfg *config.Config) {
		cfg.STT.Mode = "service_with_fallback"
		cfg.STT.ServiceBaseURL = ms.URL
		cfg.Microphone.Enabled = true
		cfg.Microphone.SampleRate = 16000
	})

	fake := audio.NewFakeMic()
	fake.InjectError(errors.New("no capture device"))
	var (
		sleepMu sync.Mutex
		sleeps  []time.Duration
	)
	srv.newMic = func(deviceIndex *int, sampleRate int) (audio.Input, error) {
		return fake, nil
	}
	srv.micSleep = func(d time.Duration) {
		sleepMu.Lock()
		sleeps = append(sleeps, d)
		sleepMu.Unlock()
	}

	if err := srv.Start(false); err != nil {
		t.Fatalf("Start must never fail on a microphone error: %v", err)
	}

	// Wait for the give-up callback to record the device status.
	deadline := time.Now().Add(5 * time.Second)
	var found bool
	for !found {
		for _, d := range srv.Store.Devices() {
			if d.DeviceID == audio.MicDeviceID && d.SourceKind == audio.MicSourceKind && !d.IngressOK {
				found = true
				break
			}
		}
		if time.Now().After(deadline) {
			t.Fatal("timed out waiting for the microphone ingress-down device status")
		}
		time.Sleep(2 * time.Millisecond)
	}

	// Initial open + 3 restarts, backoffs 1s/2s/4s.
	if got := fake.StartCount(); got != 4 {
		t.Errorf("microphone start attempts = %d, want 4 (initial + 3 restarts)", got)
	}
	sleepMu.Lock()
	got := slices.Clone(sleeps)
	sleepMu.Unlock()
	want := []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}
	if !slices.Equal(got, want) {
		t.Errorf("restart backoffs = %v, want %v", got, want)
	}

	// Health is unaffected by the microphone failure.
	if status, body := getJSON(t, srv, "/api/health"); status != 200 || body["status"] != "ok" {
		t.Errorf("health = %d %v, want 200 ok", status, body["status"])
	}

	// The devices endpoint shows the microphone as ingress-down with a null
	// audio level.
	status, body := getJSON(t, srv, "/api/devices")
	if status != 200 {
		t.Fatalf("devices status = %d, want 200", status)
	}
	devices, _ := body["devices"].([]any)
	var mic map[string]any
	for _, d := range devices {
		if m, ok := d.(map[string]any); ok && m["device_id"] == audio.MicDeviceID {
			mic = m
		}
	}
	if mic == nil {
		t.Fatalf("microphone missing from devices: %v", body["devices"])
	}
	if mic["ingress_ok"] != false {
		t.Errorf("microphone ingress_ok = %v, want false", mic["ingress_ok"])
	}
	if mic["audio_level_dbfs"] != nil {
		t.Errorf("microphone audio_level_dbfs = %v, want null", mic["audio_level_dbfs"])
	}
	if mic["source_kind"] != audio.MicSourceKind {
		t.Errorf("microphone source_kind = %v, want %q", mic["source_kind"], audio.MicSourceKind)
	}

	// Shutdown stops the microphone.
	srv.Shutdown()
	if !fake.Stopped() {
		t.Error("microphone not stopped by Shutdown")
	}
}

// On builds without the portaudio tag the real factory is a stub returning
// an error; on tagged builds it may fail on hardware-less hosts. Either
// way Start must succeed and health must stay ok.
func TestStart_MicConstructionFailureKeepsServerUp(t *testing.T) {
	// A real (loopback) STT mock answers the boot probe so the live-derived
	// components.stt stays "ok" (see TestStart_MicDisabledLeavesNoAdapter).
	ms := mockserver.New("mock transcript")
	t.Cleanup(ms.Close)
	srv := newServer(t, func(cfg *config.Config) {
		cfg.Microphone.Enabled = true
		cfg.STT.ServiceBaseURL = ms.URL
	})
	if err := srv.Start(false); err != nil {
		t.Fatalf("Start must never fail on a microphone construction error: %v", err)
	}
	if status, body := getJSON(t, srv, "/api/health"); status != 200 || body["status"] != "ok" {
		t.Errorf("health = %d %v, want 200 ok", status, body["status"])
	}
}

// Loud-degradation fix: when the microphone factory fails at construction
// (the untagged-stub case the user hit — errors.New here mirrors the stub's
// message), Start must record the ingress-down device status synchronously,
// exactly like the restart-exhaustion path (micGiveUp). Otherwise the
// microphone silently vanishes from /api/devices with only one buried ERROR
// log. The store entry is checked directly — /api/devices serializes it.
func TestStart_MicConstructionFailureRecordsIngressDown(t *testing.T) {
	srv := newServer(t, func(cfg *config.Config) { cfg.Microphone.Enabled = true })
	srv.probeSTT = func() (stt.ServiceStatus, error) {
		return stt.ServiceStatus{Available: true, Mode: stt.ModeMock}, nil
	}
	srv.newMic = func(deviceIndex *int, sampleRate int) (audio.Input, error) {
		return nil, errors.New("microphone input requires a portaudio-enabled build (rebuild with -tags portaudio and cgo)")
	}

	if err := srv.Start(false); err != nil {
		t.Fatalf("Start must never fail on a microphone construction error: %v", err)
	}

	var mic *events.DeviceStatus
	for _, d := range srv.Store.Devices() {
		if d.DeviceID == audio.MicDeviceID && d.SourceKind == audio.MicSourceKind {
			mic = &d
			break
		}
	}
	if mic == nil {
		t.Fatal("microphone missing from the store after a construction failure — " +
			"/api/devices would silently omit it instead of showing ingress_ok:false")
	}
	if mic.IngressOK {
		t.Errorf("microphone ingress_ok = %v, want false", mic.IngressOK)
	}
	if mic.LastSeen.IsZero() {
		t.Error("microphone LastSeen not recorded")
	}
}

// ---------------------------------------------------------------- Shutdown

// The oracle's finally order: mic → udp → monitor → orchestrator → http.
// Shutdown is idempotent (a second call records nothing).
func TestShutdown_RecordsPythonOrder(t *testing.T) {
	srv := newServer(t, func(cfg *config.Config) { cfg.Microphone.Enabled = true })
	fake := audio.NewFakeMic()
	srv.newMic = func(deviceIndex *int, sampleRate int) (audio.Input, error) {
		return fake, nil
	}
	var (
		mu    sync.Mutex
		steps []string
	)
	srv.onShutdownStep = func(step string) {
		mu.Lock()
		steps = append(steps, step)
		mu.Unlock()
	}

	if err := srv.Start(false); err != nil {
		t.Fatalf("Start: %v", err)
	}
	// The supervisor goroutine may not have run its first attempt yet when
	// Close fires (Close before the first open legitimately leaves the
	// inner mic untouched); wait for the fake to be running so the test
	// exercises the stop path.
	deadline := time.Now().Add(5 * time.Second)
	for !fake.Started() {
		if time.Now().After(deadline) {
			t.Fatal("microphone never started")
		}
		time.Sleep(time.Millisecond)
	}
	srv.Shutdown()
	srv.Shutdown() // idempotent

	mu.Lock()
	got := slices.Clone(steps)
	mu.Unlock()
	want := []string{"mic", "udp", "monitor", "orchestrator", "http"}
	if !slices.Equal(got, want) {
		t.Errorf("shutdown order = %v, want %v", got, want)
	}
	if !fake.Stopped() {
		t.Error("microphone not stopped")
	}
	if got := srv.UDP.BoundPort(); got != 0 {
		t.Errorf("UDP still bound after shutdown (port %d)", got)
	}
}

// TestHTTPServer_HasReadHeaderTimeout pins final-review M3: the HTTP
// server sets a ReadHeaderTimeout (10s) so a slowloris-style client cannot
// hold request-header connections open indefinitely. The body size caps
// themselves are pinned by TestEnrollOverCapReturns413 (api) and
// TestHandler_OverCap_413 (llmrelay).
func TestHTTPServer_HasReadHeaderTimeout(t *testing.T) {
	srv := newServer(t, nil)
	if srv.HTTP.ReadHeaderTimeout != 10*time.Second {
		t.Errorf("ReadHeaderTimeout = %v, want 10s", srv.HTTP.ReadHeaderTimeout)
	}
}

// TestShutdown_ClosesModelsAfterOrchestrator pins the final-review M1 fix
// (with the round-1 correction): the native ONNX sessions (wakeword Scorer,
// speaker ONNXEmbedder) are closed during Shutdown AFTER the orchestrator
// has stopped using them (Orch.Shutdown joins all pipelines/worker
// goroutines) AND AFTER the HTTP server has drained — an enroll handler
// holds the session pointer outside the embedder's mutex, so destroying the
// session while /api/enroll could still run is a use-after-destroy
// (segfault) window, and an enroll arriving after the close would lazily
// RECREATE the session, undoing the cleanup. HTTP.Shutdown drains in-flight
// requests before returning, so closing last removes both hazards while
// keeping "after the orchestrator join" true. Exactly once even when
// Shutdown is called repeatedly. The close is NOT a recorded shutdown step
// — the oracle's step list stays mic/udp/monitor/orchestrator/http.
func TestShutdown_ClosesModelsAfterOrchestrator(t *testing.T) {
	srv := newServer(t, nil)

	var (
		mu     sync.Mutex
		events []string
	)
	srv.onShutdownStep = func(step string) {
		mu.Lock()
		events = append(events, "step:"+step)
		mu.Unlock()
	}
	srv.closeModels = func() {
		mu.Lock()
		events = append(events, "closeModels")
		mu.Unlock()
	}

	srv.Shutdown()
	srv.Shutdown() // idempotent — the models close exactly once

	mu.Lock()
	got := slices.Clone(events)
	mu.Unlock()
	want := []string{"step:udp", "step:monitor", "step:orchestrator", "step:http", "closeModels"}
	if !slices.Equal(got, want) {
		t.Errorf("shutdown events = %v, want %v", got, want)
	}
}

// TestBuild_WiresCloseModels pins that Build always provides the seam, and
// that closing never-loaded native sessions is safe (both Close
// implementations no-op when no model was ever loaded — the common case
// since every loader is lazy).
func TestBuild_WiresCloseModels(t *testing.T) {
	srv := newServer(t, nil)
	if srv.closeModels == nil {
		t.Fatal("closeModels seam is nil — Build must wire native ONNX session cleanup")
	}
	srv.closeModels() // must not panic on never-loaded sessions
}

// TestBuild_AutoSendGate pins the auto-send wiring gate: the llmrelay
// AutoSender is constructed and started ONLY when llm.enabled AND
// llm.auto_send are both true. The BaseURL points at a closed loopback
// port — the worker's single attempt fails fast locally and is logged; no
// LAN traffic, ever.
func TestBuild_AutoSendGate(t *testing.T) {
	// llm disabled (built-in default) → no AutoSender.
	if srv := newServer(t, nil); srv.autoSend != nil {
		t.Error("autoSend constructed with llm disabled — gate off must mean no worker")
	}

	// relay enabled but auto_send false → no AutoSender.
	srv := newServer(t, func(cfg *config.Config) {
		cfg.LLM.Enabled = true
		cfg.LLM.BaseURL = "http://127.0.0.1:1"
	})
	if srv.autoSend != nil {
		t.Error("autoSend constructed with auto_send false — gate off must mean no worker")
	}

	// both on → AutoSender constructed, and Shutdown stops it cleanly.
	srv2 := newServer(t, func(cfg *config.Config) {
		cfg.LLM.Enabled = true
		cfg.LLM.AutoSend = true
		cfg.LLM.BaseURL = "http://127.0.0.1:1"
	})
	if srv2.autoSend == nil {
		t.Fatal("autoSend nil with llm.enabled && llm.auto_send — gate on must wire the worker")
	}

	// End-to-end through the bus: publishing a transcript reaches the
	// worker (the connection-refused error is logged and swallowed), and
	// an explicit Shutdown returns promptly — Stop joins the worker.
	transcript := "auto-send wiring check"
	srv2.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	done := make(chan struct{})
	go func() {
		defer close(done)
		srv2.Shutdown()
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Shutdown did not complete with the auto-send worker running")
	}
}

// TestBuild_WyomingStreamFactoryGate pins the wyoming streaming-STT
// wiring gate: a StreamFactory is passed to the orchestrator ONLY when
// stt.wyoming_url is set AND the resolved STT mode transcribes through
// the service (service_strict / service_with_fallback; the legacy
// "local" is the alias stt.New resolves to fallback). Mock mode never
// gets a factory — it must never dial wyoming. Building never dials:
// the factory connects on the first Trigger, not at construction.
func TestBuild_WyomingStreamFactoryGate(t *testing.T) {
	cases := []struct {
		name    string
		mode    string
		url     string
		wantSet bool
	}{
		{"strict + url", "service_strict", "tcp://127.0.0.1:10300", true},
		{"fallback + url", "service_with_fallback", "tcp://127.0.0.1:10300", true},
		{"local alias + url", "local", "tcp://127.0.0.1:10300", true},
		{"strict without url", "service_strict", "", false},
		{"mock + url never dials", "mock", "tcp://127.0.0.1:10300", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := newServer(t, func(cfg *config.Config) {
				cfg.STT.Mode = tc.mode
				cfg.STT.WyomingURL = tc.url
				cfg.STT.WyomingLanguage = "fi"
				cfg.STT.WyomingTimeoutSeconds = 7.5
			})
			if got := srv.wyomingStreams != nil; got != tc.wantSet {
				t.Errorf("wyomingStreams set = %v, want %v (mode %q, url %q)",
					got, tc.wantSet, tc.mode, tc.url)
			}
		})
	}
}

// TestBuild_OrchestratorLimits pins the config→orchestrator wiring: the
// device-table bound keys reach orchestrator.Config, and absent keys resolve
// to the orchestrator defaults (16 devices / 30 s idle).
func TestBuild_OrchestratorLimits(t *testing.T) {
	srv := newServer(t, func(c *config.Config) {
		c.Orchestrator.MaxDevices = 7
		c.Orchestrator.DeviceIdleEvictSeconds = 5
	})
	if maxD, evict := srv.Orch.Limits(); maxD != 7 || evict != 5*time.Second {
		t.Errorf("Limits() = (%d, %v), want (7, 5s)", maxD, evict)
	}

	srv2 := newServer(t, nil)
	if maxD, evict := srv2.Orch.Limits(); maxD != 16 || evict != 30*time.Second {
		t.Errorf("Limits() = (%d, %v), want (16, 30s) defaults", maxD, evict)
	}
}
