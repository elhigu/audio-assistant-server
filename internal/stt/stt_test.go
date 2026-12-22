package stt

// Tests for the STT HTTP client, ported from the Python oracle suite:
//   - tests/unit/test_whisper_service.py      (mode dispatch, probe, launcher-irrelevant)
//   - tests/unit/test_transcription.py         (normalize_text)
//   - tests/integration/test_mock_stt_service.py    (mock client path, multipart wire)
//   - tests/integration/test_stt_service_discovery.py (probe reachability/timeout)
//
// Network hygiene: every test uses an in-process httptest server or a loopback
// listener. Nothing here touches the LAN whisper box (127.0.0.1:9899) or
// LM Studio. The probe-timeout test uses a silent loopback listener that never
// responds, so the client's own deadline is the only thing that ends the probe.

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"audioserver/internal/stt/mockserver"
)

// decodeJSON reads an entire body and decodes it into v.
func decodeJSON(r io.Reader, v any) error { return json.NewDecoder(r).Decode(v) }

// testPCM is the 320-byte fixture the oracle integration tests use
// (b"\x00\x01" * 160).
func testPCM() []byte { return bytes.Repeat([]byte{0x00, 0x01}, 160) }

const (
	testProbeTimeout   = 150 * time.Millisecond
	testRequestTimeout = 5 * time.Second
)

// ---------------------------------------------------------------- helpers

// closedURL returns a loopback URL whose port is definitely not listening
// (bind then release), so connecting is refused. Mirrors the oracle's
// _closed_port() helper.
func closedURL(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve closed port: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("release closed port: %v", err)
	}
	return fmt.Sprintf("http://127.0.0.1:%d", port)
}

// silentListenerURL starts a loopback TCP listener that accepts connections and
// drains the request but NEVER responds, forcing the client to hit its own
// deadline. Cleanup closes the listener and any held connections.
func silentListenerURL(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	var mu sync.Mutex
	conns := []net.Conn{}
	done := make(chan struct{})
	go func() {
		defer close(done)
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			mu.Lock()
			conns = append(conns, c)
			mu.Unlock()
			go func(c net.Conn) {
				buf := make([]byte, 4096)
				_, _ = c.Read(buf) // drain so the client's write completes
				time.Sleep(2 * time.Second)
				c.Close()
			}(c)
		}
	}()
	t.Cleanup(func() {
		_ = ln.Close()
		<-done
		mu.Lock()
		for _, c := range conns {
			_ = c.Close()
		}
		mu.Unlock()
	})
	return "http://" + ln.Addr().String()
}

// healthServer returns an httptest server whose /health replies with `code`
// and whose other paths 404. Used to pin the 200<=code<400 availability range.
func healthServer(t *testing.T, code int) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(code)
			return
		}
		http.NotFound(w, r)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// logCapture is a slog.Handler that records messages for assertion. Tests are
// run sequentially (no t.Parallel), and the buffer is mutex-guarded, so this is
// race-safe.
type logCapture struct {
	mu  sync.Mutex
	buf strings.Builder
}

func (l *logCapture) Enabled(context.Context, slog.Level) bool { return true }
func (l *logCapture) Handle(_ context.Context, r slog.Record) error {
	l.mu.Lock()
	defer l.mu.Unlock()
	r.Attrs(func(a slog.Attr) bool {
		l.buf.WriteString(a.Key + "=" + a.Value.String() + " ")
		return true
	})
	l.buf.WriteString(r.Message)
	l.buf.WriteByte('\n')
	return nil
}
func (l *logCapture) WithAttrs([]slog.Attr) slog.Handler { return l }
func (l *logCapture) WithGroup(string) slog.Handler      { return l }
func (l *logCapture) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.buf.String()
}

// captureLogs installs a capture handler as the slog default for the duration
// of the test and returns it.
func captureLogs(t *testing.T) *logCapture {
	t.Helper()
	old := slog.Default()
	lc := &logCapture{}
	slog.SetDefault(slog.New(lc))
	t.Cleanup(func() { slog.SetDefault(old) })
	return lc
}

var hex32 = regexp.MustCompile(`^[0-9a-f]{32}$`)

// ---------------------------------------------------------------- normalize

func TestNormalizeText(t *testing.T) {
	cases := []struct {
		name, in, want string
	}{
		{"lowercases", "HELLO World", "hello world"},
		{"strips_punctuation", "Hi, there! It's me...", "hi there its me"},
		{"collapses_whitespace", "  a \t b\n\nc  ", "a b c"},
		{"empty_passthrough", "", ""},
		{"only_punctuation", "...!!??", ""},
		{"underscore_kept", "_foo bar_baz", "_foo bar_baz"},
		{"unicode_letters_kept", "GRÜße, KÄRCHER!", "grüße kärcher"},
		{"unicode_punctuation_stripped", "¿Qué pasa? — nada…", "qué pasa nada"},
		{"internal_spaces_collapse", "a    b\t\t c", "a b c"},
		{"trailing_newline_trimmed", "hello\n\n", "hello"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := NormalizeText(c.in); got != c.want {
				t.Errorf("NormalizeText(%q) = %q, want %q", c.in, got, c.want)
			}
		})
	}
}

// ---------------------------------------------------------------- New / modes

func TestNew_AcceptsAllKnownModes(t *testing.T) {
	for _, mode := range []string{ModeLocal, ModeStrict, ModeFallback, ModeMock} {
		svc, err := New(mode, "http://127.0.0.1:1", testProbeTimeout, testRequestTimeout)
		if err != nil {
			t.Errorf("New(%q) returned error %v, want nil", mode, err)
		}
		if svc == nil {
			t.Errorf("New(%q) returned nil service", mode)
		}
	}
}

func TestNew_UnknownModeRejected(t *testing.T) {
	svc, err := New("carrier_pigeon", "http://127.0.0.1:1", testProbeTimeout, testRequestTimeout)
	if err == nil {
		t.Fatalf("New(unknown mode) = %v, want error", svc)
	}
	if svc != nil {
		t.Errorf("New(unknown mode) returned non-nil service %v with error", svc)
	}
}

func TestNew_LocalAliasLogsWarning(t *testing.T) {
	lc := captureLogs(t)
	_, err := New(ModeLocal, closedURL(t), testProbeTimeout, testRequestTimeout)
	if err != nil {
		t.Fatalf("New(local) error: %v", err)
	}
	const want = "stt mode 'local' is not supported; using service_with_fallback"
	if !strings.Contains(lc.String(), want) {
		t.Errorf("New(local) did not log alias warning.\nwant substring: %q\ngot logs:\n%s", want, lc.String())
	}
}

func TestNew_LocalAliasBehavesAsFallback(t *testing.T) {
	// Capture logs so the alias warning + fallback warnings don't spam stderr.
	captureLogs(t)
	svc, err := New(ModeLocal, closedURL(t), testProbeTimeout, testRequestTimeout)
	if err != nil {
		t.Fatalf("New(local): %v", err)
	}
	// "local" resolves to fallback: an unreachable service degrades to the
	// label rather than erroring.
	got, terr := svc.Transcribe(testPCM())
	if terr != nil {
		t.Errorf("Transcribe in local-alias (fallback) mode returned error %v, want nil", terr)
	}
	if got != FallbackTranscript {
		t.Errorf("Transcribe in local-alias mode = %q, want %q", got, FallbackTranscript)
	}
	// The recorded status reports the RESOLVED mode, not "local".
	st, _ := svc.CheckAvailable()
	if st.Mode != ModeFallback {
		t.Errorf("local-alias status.Mode = %q, want %q (resolved)", st.Mode, ModeFallback)
	}
}

// TestResolveMode pins the alias mapping as the SINGLE source both stt.New
// and the server's wyoming wiring gate use (review finding: duplicated
// mappings could silently diverge from the effective transcription mode).
func TestResolveMode(t *testing.T) {
	captureLogs(t) // New(local) logs the alias warning
	cases := []struct{ in, want string }{
		{ModeLocal, ModeFallback},
		{ModeStrict, ModeStrict},
		{ModeFallback, ModeFallback},
		{ModeMock, ModeMock},
		{"", ""}, // unknown modes pass through; New validates them
		{"carrier_pigeon", "carrier_pigeon"},
	}
	for _, tc := range cases {
		if got := ResolveMode(tc.in); got != tc.want {
			t.Errorf("ResolveMode(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	// New's effective mode is exactly ResolveMode for every known mode.
	for _, mode := range []string{ModeLocal, ModeStrict, ModeFallback, ModeMock} {
		svc, err := New(mode, "http://127.0.0.1:1", testProbeTimeout, testRequestTimeout)
		if err != nil {
			t.Fatalf("New(%q): %v", mode, err)
		}
		if svc.mode != ResolveMode(mode) {
			t.Errorf("New(%q) resolved mode = %q, want ResolveMode = %q", mode, svc.mode, ResolveMode(mode))
		}
	}
}

// ---------------------------------------------------------------- CheckAvailable

func TestCheckAvailable_MockServerTrue(t *testing.T) {
	captureLogs(t)
	mock := mockserver.New("mock transcript")
	defer mock.Close()
	svc, err := New(ModeStrict, mock.URL, testProbeTimeout, testRequestTimeout)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	st, cerr := svc.CheckAvailable()
	if cerr != nil {
		t.Fatalf("CheckAvailable error: %v", cerr)
	}
	if !st.Available {
		t.Errorf("CheckAvailable against mock = unavailable, want available")
	}
	if st.Error != "" {
		t.Errorf("CheckAvailable error field = %q, want empty on success", st.Error)
	}
	if st.Mode != ModeStrict {
		t.Errorf("status.Mode = %q, want %q", st.Mode, ModeStrict)
	}
	if st.LastCheck.IsZero() {
		t.Errorf("status.LastCheck is zero, want a timestamp")
	}
	// Status() reflects the last probe.
	if got := svc.Status(); !got.Available || got.LastCheck.IsZero() {
		t.Errorf("Status() = %+v, want the recorded available probe", got)
	}
}

func TestCheckAvailable_ClosedPortRecordsError(t *testing.T) {
	captureLogs(t)
	svc, _ := New(ModeStrict, closedURL(t), testProbeTimeout, testRequestTimeout)
	st, cerr := svc.CheckAvailable()
	if cerr != nil {
		t.Fatalf("CheckAvailable must not return a transport error, got %v", cerr)
	}
	if st.Available {
		t.Errorf("CheckAvailable against closed port = available, want unavailable")
	}
	if st.Error == "" {
		t.Errorf("CheckAvailable Error = empty, want a diagnostic string")
	}
	if st.LastCheck.IsZero() {
		t.Errorf("status.LastCheck is zero, want a timestamp")
	}
}

func TestCheckAvailable_ProbeTimeoutBounded(t *testing.T) {
	captureLogs(t)
	url := silentListenerURL(t)
	svc, _ := New(ModeStrict, url, testProbeTimeout, testRequestTimeout)
	start := time.Now()
	st, cerr := svc.CheckAvailable()
	elapsed := time.Since(start)
	if cerr != nil {
		t.Fatalf("CheckAvailable must not return a transport error, got %v", cerr)
	}
	if st.Available {
		t.Errorf("silent listener = available, want unavailable")
	}
	if st.Error == "" {
		t.Errorf("probe timeout did not record an error string")
	}
	// Must return within 2× the probe budget (the oracle pins < 2.0s for a
	// 0.3s timeout; here 150ms → < 300ms).
	if elapsed >= 2*testProbeTimeout {
		t.Errorf("probe took %v, want < %v (2× probeTimeout)", elapsed, 2*testProbeTimeout)
	}
}

func TestCheckAvailable_StatusRange(t *testing.T) {
	captureLogs(t)
	cases := []struct {
		code int
		want bool
	}{
		{200, true},
		{399, true},  // upper edge of 200<=code<400
		{400, false}, // first rejected code
	}
	for _, c := range cases {
		t.Run(fmt.Sprintf("code_%d", c.code), func(t *testing.T) {
			srv := healthServer(t, c.code)
			svc, _ := New(ModeStrict, srv.URL, testProbeTimeout, testRequestTimeout)
			st, _ := svc.CheckAvailable()
			if st.Available != c.want {
				t.Errorf("health %d: Available = %v, want %v (range 200<=code<400)", c.code, st.Available, c.want)
			}
		})
	}
}

// ---------------------------------------------------------------- Transcribe dispatch

func TestTranscribe_StrictUnreachableFailsFast(t *testing.T) {
	captureLogs(t)
	svc, _ := New(ModeStrict, closedURL(t), testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err == nil {
		t.Fatalf("strict unreachable: Transcribe = %q, nil error; want error", got)
	}
	if !strings.Contains(err.Error(), "stt service unreachable at") {
		t.Errorf("strict unreachable error = %q, want it to contain %q", err.Error(), "stt service unreachable at")
	}
	if got != "" {
		t.Errorf("strict unreachable returned %q, want empty string with the error", got)
	}
	if st := svc.Status(); st.Available {
		t.Errorf("strict unreachable: Status().Available = true, want false")
	}
}

func TestTranscribe_MockUnreachableFailsFast(t *testing.T) {
	captureLogs(t)
	// mock mode routes through the same HTTP client path and fails fast like strict.
	svc, _ := New(ModeMock, closedURL(t), testProbeTimeout, testRequestTimeout)
	if _, err := svc.Transcribe(testPCM()); err == nil {
		t.Fatalf("mock unreachable: Transcribe returned nil error, want error")
	} else if !strings.Contains(err.Error(), "stt service unreachable at") {
		t.Errorf("mock unreachable error = %q, want %q substring", err.Error(), "stt service unreachable at")
	}
}

func TestTranscribe_FallbackUnreachableReturnsLabel(t *testing.T) {
	captureLogs(t)
	svc, _ := New(ModeFallback, closedURL(t), testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err != nil {
		t.Fatalf("fallback unreachable: Transcribe returned error %v, want nil", err)
	}
	if got != FallbackTranscript {
		t.Errorf("fallback unreachable = %q, want %q", got, FallbackTranscript)
	}
}

// countingSTT returns an httptest server: /health → 200, and
// /v1/audio/transcriptions → `transcriptionCode` with a JSON body, counting
// how many transcription requests arrive (to pin "exactly one attempt, no
// retries"). The counter is atomic so the test goroutine can read it without a
// data race against the server handler goroutine.
func countingSTT(t *testing.T, transcriptionCode int, transcriptionBody string) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok","model":"mock-whisper"}`))
		case "/v1/audio/transcriptions":
			count.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(transcriptionCode)
			_, _ = w.Write([]byte(transcriptionBody))
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, &count
}

func TestTranscribe_FallbackRequestFailureReturnsLabel_NoRetry(t *testing.T) {
	captureLogs(t)
	srv, count := countingSTT(t, http.StatusInternalServerError, `{"error":"boom"}`)
	svc, _ := New(ModeFallback, srv.URL, testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err != nil {
		t.Fatalf("fallback request-500: Transcribe returned error %v, want nil (degrade to label)", err)
	}
	if got != FallbackTranscript {
		t.Errorf("fallback request-500 = %q, want %q", got, FallbackTranscript)
	}
	if count.Load() != 1 {
		t.Errorf("transcription attempts = %d, want exactly 1 (no retries)", count.Load())
	}
}

func TestTranscribe_StrictRequestFailureErrors(t *testing.T) {
	captureLogs(t)
	srv, count := countingSTT(t, http.StatusInternalServerError, `{"error":"boom"}`)
	svc, _ := New(ModeStrict, srv.URL, testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err == nil {
		t.Fatalf("strict request-500: Transcribe = %q, nil error; want error", got)
	}
	if count.Load() != 1 {
		t.Errorf("transcription attempts = %d, want exactly 1 (no retries)", count.Load())
	}
}

func TestTranscribe_MissingTextReturnsLabel(t *testing.T) {
	// A 200 response with no "text" field: parity with the oracle returns
	// FALLBACK_TRANSCRIPT (not an error) in BOTH strict and fallback modes.
	captureLogs(t)
	srv, _ := countingSTT(t, http.StatusOK, `{"task":"transcribe"}`)
	for _, mode := range []string{ModeStrict, ModeFallback} {
		t.Run(mode, func(t *testing.T) {
			svc, _ := New(mode, srv.URL, testProbeTimeout, testRequestTimeout)
			got, err := svc.Transcribe(testPCM())
			if err != nil {
				t.Errorf("mode %s missing-text: Transcribe error = %v, want nil", mode, err)
			}
			if got != FallbackTranscript {
				t.Errorf("mode %s missing-text = %q, want %q", mode, got, FallbackTranscript)
			}
		})
	}
}

// ---------------------------------------------------------------- mock client path (integration)

func TestTranscribe_MockServerClientPath(t *testing.T) {
	captureLogs(t)
	pcm := testPCM()
	mock := mockserver.NewWithTranscripts(map[string]string{"audio.wav": "This is the mock transcript."}, "default")
	defer mock.Close()

	svc, err := New(ModeStrict, mock.URL, testProbeTimeout, testRequestTimeout)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	got, terr := svc.Transcribe(pcm)
	if terr != nil {
		t.Fatalf("Transcribe error: %v", terr)
	}
	// Normalized by the client: trailing "." stripped, lowercased.
	if got != "this is the mock transcript" {
		t.Errorf("Transcribe = %q, want %q", got, "this is the mock transcript")
	}
	if mock.RequestCount() != 1 {
		t.Errorf("RequestCount = %d, want 1", mock.RequestCount())
	}

	// Multipart wire format recorded by the mock.
	ct := mock.LastContentType()
	if !strings.HasPrefix(ct, "multipart/form-data; boundary=") {
		t.Errorf("LastContentType = %q, want prefix %q", ct, "multipart/form-data; boundary=")
	}
	boundary := strings.TrimPrefix(ct, "multipart/form-data; boundary=")
	if !hex32.MatchString(boundary) {
		t.Errorf("boundary = %q (len %d), want 32 hex chars", boundary, len(boundary))
	}
	wav := mock.LastWAVBytes()
	if !bytes.HasPrefix(wav, []byte("RIFF")) {
		t.Errorf("LastWAVBytes does not start with RIFF: %x", wav[:min(8, len(wav))])
	}
	if !bytes.HasSuffix(wav, pcm) {
		t.Errorf("LastWAVBytes does not end with the raw PCM payload")
	}
	if len(wav) != 44+len(pcm) {
		t.Errorf("LastWAVBytes len = %d, want %d (44-byte header + pcm)", len(wav), 44+len(pcm))
	}
}

func TestTranscribe_MockServerDefaultText(t *testing.T) {
	captureLogs(t)
	mock := mockserver.New("default mock text")
	defer mock.Close()
	svc, _ := New(ModeStrict, mock.URL, testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err != nil {
		t.Fatalf("Transcribe error: %v", err)
	}
	if got != "default mock text" {
		t.Errorf("Transcribe = %q, want %q", got, "default mock text")
	}
}

func TestTranscribe_MockModeRoutesSameHTTPPath(t *testing.T) {
	captureLogs(t)
	mock := mockserver.NewWithTranscripts(map[string]string{"audio.wav": "This is the mock transcript."}, "default")
	defer mock.Close()
	svc, _ := New(ModeMock, mock.URL, testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err != nil {
		t.Fatalf("Transcribe error: %v", err)
	}
	if got != "this is the mock transcript" {
		t.Errorf("mock-mode Transcribe = %q, want %q", got, "this is the mock transcript")
	}
	if mock.RequestCount() != 1 {
		t.Errorf("RequestCount = %d, want 1", mock.RequestCount())
	}
}

func TestTranscribe_FallbackUsesServiceWhenReachable(t *testing.T) {
	captureLogs(t)
	mock := mockserver.NewWithTranscripts(map[string]string{"audio.wav": "Remote-Like answer"}, "local fallback")
	defer mock.Close()
	svc, _ := New(ModeFallback, mock.URL, testProbeTimeout, testRequestTimeout)
	got, err := svc.Transcribe(testPCM())
	if err != nil {
		t.Fatalf("Transcribe error: %v", err)
	}
	// Normalization strips the hyphen: "Remote-Like" → "remotelike".
	if got != "remotelike answer" {
		t.Errorf("Transcribe = %q, want %q", got, "remotelike answer")
	}
}

// ---------------------------------------------------------------- multipart encoder wire format

func TestEncodeMultipartFile_WireFormat(t *testing.T) {
	captureLogs(t)
	payload := []byte("RIFF....PCM")
	body, ct := encodeMultipartFile("audio.wav", payload)

	if !strings.HasPrefix(ct, "multipart/form-data; boundary=") {
		t.Fatalf("contentType = %q, want multipart/form-data; boundary= prefix", ct)
	}
	boundary := strings.TrimPrefix(ct, "multipart/form-data; boundary=")
	if len(boundary) != 32 {
		t.Errorf("boundary length = %d, want 32", len(boundary))
	}
	if _, err := hex.DecodeString(boundary); err != nil || !hex32.MatchString(boundary) {
		t.Errorf("boundary = %q, want 32 lowercase hex chars", boundary)
	}

	delim := []byte("--" + boundary)
	// Header block, in the oracle's exact order.
	wantHeader := append(append([]byte{}, delim...),
		[]byte("\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n")...)
	if !bytes.HasPrefix(body, wantHeader) {
		t.Errorf("body header = %q, want prefix %q", body[:min(len(body), len(wantHeader))], wantHeader)
	}
	// Payload verbatim after the header.
	if !bytes.Contains(body, payload) {
		t.Errorf("body does not contain the payload verbatim")
	}
	// Closing delimiter + trailer.
	wantFooter := append(append([]byte("\r\n"), delim...), []byte("--\r\n")...)
	if !bytes.HasSuffix(body, wantFooter) {
		t.Errorf("body suffix = %q, want %q", body[max(0, len(body)-len(wantFooter)):], wantFooter)
	}
}

// ---------------------------------------------------------------- mock server contract

func TestMockServer_Contract(t *testing.T) {
	captureLogs(t)
	mock := mockserver.NewWithTranscripts(map[string]string{"audio.wav": "fixture text"}, "fallback text")
	defer mock.Close()

	// /health serves the probe.
	resp, err := http.Get(mock.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Errorf("GET /health status = %d, want 200", resp.StatusCode)
	}
	var health map[string]any
	if err := decodeJSON(resp.Body, &health); err != nil {
		t.Fatalf("decode /health: %v", err)
	}
	if health["status"] != "ok" || health["model"] != "mock-whisper" {
		t.Errorf("/health body = %v, want status=ok model=mock-whisper", health)
	}

	// POST /v1/audio/transcriptions with a WAV file part named "audio.wav".
	wav := PCM16ToWAV(testPCM(), 16000, 1)
	body, ct := encodeMultipartFile("audio.wav", wav)
	req, _ := http.NewRequest(http.MethodPost, mock.URL+"/v1/audio/transcriptions", bytes.NewReader(body))
	req.Header.Set("Content-Type", ct)
	resp2, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST transcriptions: %v", err)
	}
	defer resp2.Body.Close()
	if resp2.StatusCode != 200 {
		t.Errorf("POST transcriptions status = %d, want 200", resp2.StatusCode)
	}
	var out struct {
		Text string `json:"text"`
		Task string `json:"task"`
	}
	if err := decodeJSON(resp2.Body, &out); err != nil {
		t.Fatalf("decode transcriptions: %v", err)
	}
	if out.Text != "fixture text" {
		t.Errorf("transcription text = %q, want %q (keyed by filename)", out.Text, "fixture text")
	}
	if out.Task != "transcribe" {
		t.Errorf("transcription task = %q, want %q", out.Task, "transcribe")
	}

	// The mock recorded the request.
	if mock.RequestCount() != 1 {
		t.Errorf("RequestCount = %d, want 1", mock.RequestCount())
	}
	if mock.LastContentType() != ct {
		t.Errorf("LastContentType = %q, want %q", mock.LastContentType(), ct)
	}
	if !bytes.Equal(mock.LastWAVBytes(), wav) {
		t.Errorf("LastWAVBytes = %x, want the decoded WAV %x", mock.LastWAVBytes(), wav)
	}

	// Unknown filename → default text.
	body2, ct2 := encodeMultipartFile("other.wav", wav)
	req2, _ := http.NewRequest(http.MethodPost, mock.URL+"/v1/audio/transcriptions", bytes.NewReader(body2))
	req2.Header.Set("Content-Type", ct2)
	resp3, err := http.DefaultClient.Do(req2)
	if err != nil {
		t.Fatalf("POST transcriptions (other): %v", err)
	}
	defer resp3.Body.Close()
	var out2 struct {
		Text string `json:"text"`
	}
	_ = decodeJSON(resp3.Body, &out2)
	if out2.Text != "fallback text" {
		t.Errorf("unknown-filename text = %q, want %q (default)", out2.Text, "fallback text")
	}
}
