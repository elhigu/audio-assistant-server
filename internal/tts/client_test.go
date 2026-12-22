package tts

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// buildWAV assembles a canonical RIFF/WAVE body (12-byte header + one 16-byte
// fmt chunk + one data chunk) with the given fmt fields and PCM payload, so
// tests can pin valid and malformed containers without external fixtures.
func buildWAV(format, channels, bits, rate int, pcm []byte) []byte {
	var out []byte
	out = append(out, []byte("RIFF")...)
	out = binary.LittleEndian.AppendUint32(out, 0) // patched below
	out = append(out, []byte("WAVE")...)
	out = append(out, []byte("fmt ")...)
	out = binary.LittleEndian.AppendUint32(out, 16)
	out = binary.LittleEndian.AppendUint16(out, uint16(format))
	out = binary.LittleEndian.AppendUint16(out, uint16(channels))
	out = binary.LittleEndian.AppendUint32(out, uint32(rate))
	out = binary.LittleEndian.AppendUint32(out, uint32(rate*channels*bits/8)) // byte rate
	out = binary.LittleEndian.AppendUint16(out, uint16(channels*bits/8))      // block align
	out = binary.LittleEndian.AppendUint16(out, uint16(bits))
	out = append(out, []byte("data")...)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(pcm)))
	out = append(out, pcm...)
	binary.LittleEndian.PutUint32(out[4:], uint32(len(out)-8))
	return out
}

// serveWAV answers every request with body.
func serveWAV(t *testing.T, body []byte) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestSynthesize_RequestShape(t *testing.T) {
	var (
		gotMethod string
		gotPath   string
		gotBody   map[string]any
	)
	// A non-RIFF body exercises the raw-PCM fallback: a server answering
	// bare PCM16LE has its body passed through at DefaultSampleRate.
	pcm := []byte{0x01, 0x02, 0x03, 0x04}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotMethod = r.Method
		gotPath = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &gotBody); err != nil {
			t.Errorf("request body is not JSON: %v", err)
		}
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(pcm)
	}))
	defer srv.Close()

	c := New(Config{BaseURL: srv.URL, Voice: "F1"})
	got, rate, err := c.Synthesize(context.Background(), "hello there", 0)
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if gotMethod != http.MethodPost {
		t.Errorf("method = %s, want POST", gotMethod)
	}
	if !strings.HasSuffix(gotPath, "/tts") {
		t.Errorf("path = %s, want it to end with /tts (native endpoint)", gotPath)
	}
	if gotBody["text"] != "hello there" || gotBody["voice"] != "F1" || gotBody["response_format"] != "wav" {
		t.Errorf("request body = %v, want text/voice/response_format=wav", gotBody)
	}
	if _, ok := gotBody["lang"]; ok {
		t.Errorf("request body = %v, want no lang key when Language is empty", gotBody)
	}
	if _, ok := gotBody["steps"]; ok {
		t.Errorf("request body = %v, want no steps key when Steps is unset", gotBody)
	}
	if string(got) != string(pcm) {
		t.Errorf("pcm = %v, want %v (raw fallback passthrough)", got, pcm)
	}
	if rate != DefaultSampleRate {
		t.Errorf("rate = %d, want %d (raw fallback default)", rate, DefaultSampleRate)
	}
}

func TestSynthesize_WAVResponse(t *testing.T) {
	// A valid 44.1 kHz mono 16-bit WAV: the header is stripped and the
	// payload's actual rate propagates to the caller (speakback resamples
	// it to the speaker's rate from here on).
	pcm := make([]byte, 882) // 441 samples
	for i := range pcm {
		pcm[i] = byte(i)
	}
	body := buildWAV(1, 1, 16, 44100, pcm)
	srv := serveWAV(t, body)

	c := New(Config{BaseURL: srv.URL, Voice: "F1"})
	got, rate, err := c.Synthesize(context.Background(), "hei", 0)
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if string(got) != string(pcm) {
		t.Errorf("pcm = %v…, want the data-chunk payload (%d bytes)", got[:min(len(got), 8)], len(pcm))
	}
	if rate != 44100 {
		t.Errorf("rate = %d, want 44100 (the WAV header's rate)", rate)
	}
}

func TestSynthesize_TruncatedWAV(t *testing.T) {
	// A RIFF/WAVE body whose fmt chunk is cut short is a malformed WAV,
	// not a raw-PCM fallback: it must error, never play garbage.
	full := buildWAV(1, 1, 16, 44100, []byte{1, 2, 3, 4})
	srv := serveWAV(t, full[:24])

	c := New(Config{BaseURL: srv.URL})
	if _, _, err := c.Synthesize(context.Background(), "hi", 0); err == nil {
		t.Fatal("want error for a truncated WAV body")
	} else if !strings.Contains(err.Error(), "truncated") {
		t.Errorf("error = %v, want it to name the truncation", err)
	}
}

// TestSynthesize_BaseURLTrailingSlash pins finding 15: the endpoint was
// appended to BaseURL without trimming, so a trailing slash (".../v1/")
// produced a double-slash path typical servers answer 404 for — every
// reply then ended as tts_skipped{synth-error}. The client trims.
func TestSynthesize_BaseURLTrailingSlash(t *testing.T) {
	var gotPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		_, _ = io.ReadAll(r.Body)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte{1, 2}) // non-RIFF: raw-PCM fallback passthrough
	}))
	defer srv.Close()

	c := New(Config{BaseURL: srv.URL + "/v1/", API: "openai", Model: "m"})
	if _, _, err := c.Synthesize(context.Background(), "hi", 0); err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if gotPath != "/v1/audio/speech" {
		t.Errorf("path = %q, want /v1/audio/speech (a trailing slash must not double)", gotPath)
	}
}

// TestSynthesize_WAVStreamingPlaceholderSize pins finding 15's WAV half:
// a server streaming the response announces an unknown-length data chunk
// with the RIFF placeholder size 0xFFFFFFFF; the client rejected it as
// "truncated". The placeholder means "rest of the body".
func TestSynthesize_WAVStreamingPlaceholderSize(t *testing.T) {
	pcm := make([]byte, 64)
	body := buildWAV(1, 1, 16, 24000, pcm)
	// buildWAV layout: 12-byte RIFF header + 24-byte fmt chunk, so the
	// data chunk's size field sits at offset 40.
	binary.LittleEndian.PutUint32(body[40:], 0xFFFFFFFF)
	binary.LittleEndian.PutUint32(body[4:], uint32(len(body)-8))
	srv := serveWAV(t, body)

	c := New(Config{BaseURL: srv.URL, Voice: "F1"})
	got, rate, err := c.Synthesize(context.Background(), "hi", 0)
	if err != nil {
		t.Fatalf("Synthesize with a streaming placeholder size: %v", err)
	}
	if string(got) != string(pcm) {
		t.Errorf("pcm = %v…, want the full data payload (%d bytes)", got[:min(len(got), 8)], len(pcm))
	}
	if rate != 24000 {
		t.Errorf("rate = %d, want 24000 (the WAV header's rate)", rate)
	}
}

func TestSynthesize_UnsupportedWAV(t *testing.T) {
	pcm := []byte{1, 2, 3, 4}
	tests := []struct {
		name         string
		format       int
		channels     int
		bits         int
		wantContains string
	}{
		{"float_format", 3, 1, 16, "format 3"},
		{"8_bit", 1, 1, 8, "bit depth 8"},
		{"32_bit", 1, 1, 32, "bit depth 32"},
		{"stereo", 1, 2, 16, "channel count 2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			srv := serveWAV(t, buildWAV(tt.format, tt.channels, tt.bits, 44100, pcm))
			c := New(Config{BaseURL: srv.URL})
			_, _, err := c.Synthesize(context.Background(), "hi", 0)
			if err == nil {
				t.Fatalf("want error for %s WAV", tt.name)
			}
			if !strings.Contains(err.Error(), tt.wantContains) {
				t.Errorf("error = %v, want it to mention %q", err, tt.wantContains)
			}
		})
	}
}

func TestSynthesize_LanguageField(t *testing.T) {
	t.Run("present_when_set", func(t *testing.T) {
		var gotBody map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(raw, &gotBody)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
		}))
		defer srv.Close()
		c := New(Config{BaseURL: srv.URL, Voice: "F1", Language: "fi"})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if gotBody["lang"] != "fi" {
			t.Errorf("lang = %v, want %q", gotBody["lang"], "fi")
		}
	})
	t.Run("omitted_when_empty", func(t *testing.T) {
		var gotBody map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(raw, &gotBody)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
		}))
		defer srv.Close()
		c := New(Config{BaseURL: srv.URL})
		if _, _, err := c.Synthesize(context.Background(), "hi", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := gotBody["lang"]; ok {
			t.Errorf("lang key present (%v), want it omitted when Language is empty", gotBody["lang"])
		}
	})
}

func TestSynthesize_StepsField(t *testing.T) {
	serve := func(t *testing.T) (*httptest.Server, *map[string]any) {
		gotBody := &map[string]any{}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(raw, gotBody)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
		}))
		t.Cleanup(srv.Close)
		return srv, gotBody
	}
	t.Run("omitted_when_zero", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{BaseURL: srv.URL, Voice: "F1"})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["steps"]; ok {
			t.Errorf("steps key present (%v), want it omitted when Steps is 0 (server default applies)", (*gotBody)["steps"])
		}
	})
	t.Run("present_when_set", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{BaseURL: srv.URL, Voice: "F1", Steps: 4})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if v, ok := (*gotBody)["steps"]; !ok || v != float64(4) {
			t.Errorf("steps = %v (present=%t), want 4", v, ok)
		}
	})
	t.Run("omitted_when_negative", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{BaseURL: srv.URL, Voice: "F1", Steps: -3})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["steps"]; ok {
			t.Errorf("steps key present (%v), want it omitted when Steps <= 0", (*gotBody)["steps"])
		}
	})
}

func TestSynthesize_PerRequestSteps(t *testing.T) {
	// The per-request step count wins over Config.Steps; <= 0 falls back
	// to Config.Steps (and <= 0 there omits the key — pinned by
	// TestSynthesize_StepsField). speakback passes the first chunk's
	// latency-focused steps, then the higher-quality steps_rest for the
	// later chunks; this pins the wire value each produces.
	var (
		mu     sync.Mutex
		bodies []map[string]any
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
	}))
	defer srv.Close()

	c := New(Config{BaseURL: srv.URL, Voice: "F1", Steps: 4})
	// 0 → the config default (4); 8 → the per-request override.
	for _, steps := range []int{0, 8} {
		if _, _, err := c.Synthesize(context.Background(), "hei", steps); err != nil {
			t.Fatalf("Synthesize(steps=%d): %v", steps, err)
		}
	}
	// A client WITHOUT Config.Steps still honors a positive per-request count.
	u := New(Config{BaseURL: srv.URL, Voice: "F1"})
	if _, _, err := u.Synthesize(context.Background(), "hei", 6); err != nil {
		t.Fatalf("Synthesize(steps=6): %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	want := []float64{4, 8, 6}
	if len(bodies) != len(want) {
		t.Fatalf("%d requests recorded, want %d", len(bodies), len(want))
	}
	for i, wv := range want {
		if v, ok := bodies[i]["steps"]; !ok || v != wv {
			t.Errorf("request %d steps = %v (present=%t), want %v", i, v, ok, wv)
		}
	}
}

func TestSynthesize_OpenAIDialect(t *testing.T) {
	// The audio.cpp OpenAI-compatible dialect: POST /v1/audio/speech with
	// model/input/voice/language/num_inference_steps/response_format, and
	// the shared response handling returns the WAV payload + its rate.
	pcm := make([]byte, 882) // 441 samples
	for i := range pcm {
		pcm[i] = byte(i)
	}
	body := buildWAV(1, 1, 16, 44100, pcm)

	var (
		gotMethod string
		gotPath   string
		gotBody   map[string]any
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotMethod = r.Method
		gotPath = r.URL.Path
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &gotBody)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(body)
	}))
	defer srv.Close()

	c := New(Config{API: "openai", BaseURL: srv.URL + "/v1", Model: "supertonic", Voice: "F1", Language: "fi", Steps: 8})
	got, rate, err := c.Synthesize(context.Background(), "hei maailma", 0)
	if err != nil {
		t.Fatalf("Synthesize: %v", err)
	}
	if gotMethod != http.MethodPost {
		t.Errorf("method = %s, want POST", gotMethod)
	}
	if gotPath != "/v1/audio/speech" {
		t.Errorf("path = %s, want /v1/audio/speech (openai endpoint)", gotPath)
	}
	want := map[string]any{
		"model":               "supertonic",
		"input":               "hei maailma",
		"voice":               "F1",
		"language":            "fi",
		"num_inference_steps": float64(8),
		"response_format":     "wav",
	}
	if !reflect.DeepEqual(gotBody, want) {
		t.Errorf("request body = %v, want exactly %v", gotBody, want)
	}
	if string(got) != string(pcm) {
		t.Errorf("pcm = %v…, want the data-chunk payload (%d bytes)", got[:min(len(got), 8)], len(pcm))
	}
	if rate != 44100 {
		t.Errorf("rate = %d, want 44100 (the WAV header's rate)", rate)
	}
}

func TestSynthesize_OpenAIDialect_OmittedFields(t *testing.T) {
	serve := func(t *testing.T) (*httptest.Server, *map[string]any) {
		gotBody := &map[string]any{}
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			raw, _ := io.ReadAll(r.Body)
			_ = json.Unmarshal(raw, gotBody)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
		}))
		t.Cleanup(srv.Close)
		return srv, gotBody
	}
	t.Run("no_steps_when_unset", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{API: "openai", BaseURL: srv.URL, Model: "supertonic", Voice: "F1"})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["num_inference_steps"]; ok {
			t.Errorf("num_inference_steps key present (%v), want it omitted when steps <= 0 (server default applies)", (*gotBody)["num_inference_steps"])
		}
	})
	t.Run("no_steps_when_negative", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{API: "openai", BaseURL: srv.URL, Model: "supertonic", Voice: "F1", Steps: -3})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["num_inference_steps"]; ok {
			t.Errorf("num_inference_steps key present (%v), want it omitted when steps <= 0", (*gotBody)["num_inference_steps"])
		}
	})
	t.Run("no_language_when_empty", func(t *testing.T) {
		srv, gotBody := serve(t)
		c := New(Config{API: "openai", BaseURL: srv.URL, Model: "supertonic", Voice: "F1"})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["language"]; ok {
			t.Errorf("language key present (%v), want it omitted when Language is empty", (*gotBody)["language"])
		}
	})
	t.Run("never_sends_speed", func(t *testing.T) {
		// "speed" exists on the audio.cpp server but is intentionally NOT
		// sent: its default 1.05 matches the Python engine's default.
		srv, gotBody := serve(t)
		c := New(Config{API: "openai", BaseURL: srv.URL, Model: "supertonic", Voice: "F1", Language: "fi", Steps: 8})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize: %v", err)
		}
		if _, ok := (*gotBody)["speed"]; ok {
			t.Errorf("speed key present (%v), want it never sent", (*gotBody)["speed"])
		}
	})
}

func TestSynthesize_NativeDialectUnchanged(t *testing.T) {
	// The native dialect (API "" / "native") keeps posting the exact
	// pre-openai request shape to /tts: no model/input/num_inference_steps
	// keys — Config.Model exists for validation only on this path.
	var gotBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &gotBody)
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(buildWAV(1, 1, 16, 44100, []byte{1, 2}))
	}))
	defer srv.Close()
	want := map[string]any{"text": "hei", "voice": "F1", "lang": "fi", "steps": float64(4), "response_format": "wav"}
	for _, api := range []string{"", "native"} {
		gotBody = nil
		c := New(Config{API: api, BaseURL: srv.URL, Model: "supertonic", Voice: "F1", Language: "fi", Steps: 4})
		if _, _, err := c.Synthesize(context.Background(), "hei", 0); err != nil {
			t.Fatalf("Synthesize(api=%q): %v", api, err)
		}
		if !reflect.DeepEqual(gotBody, want) {
			t.Errorf("api=%q body = %v, want exactly %v", api, gotBody, want)
		}
	}
}

func TestSynthesize_StatusError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "secret backend detail", http.StatusInternalServerError)
	}))
	defer srv.Close()

	c := New(Config{BaseURL: srv.URL})
	_, _, err := c.Synthesize(context.Background(), "hi", 0)
	var se *StatusError
	if !errors.As(err, &se) {
		t.Fatalf("err = %v (%T), want *StatusError", err, err)
	}
	if se.StatusCode != http.StatusInternalServerError {
		t.Errorf("StatusCode = %d, want 500", se.StatusCode)
	}
	// Body-free like the hermes client: error strings must not carry the
	// upstream response body.
	if strings.Contains(err.Error(), "secret backend detail") {
		t.Errorf("error leaks response body: %v", err)
	}
}

func TestSynthesize_ContextDeadline(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-time.After(2 * time.Second):
		}
	}))
	defer srv.Close()

	c := New(Config{BaseURL: srv.URL, TimeoutSeconds: 5})
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, _, err := c.Synthesize(ctx, "hi", 0); err == nil {
		t.Fatal("want error when the context deadline fires")
	}
}

func TestNew_ResolvesTimeout(t *testing.T) {
	if c := New(Config{}); c.timeout != 120*time.Second {
		t.Errorf("default timeout = %v, want 120s", c.timeout)
	}
	if c := New(Config{TimeoutSeconds: 30}); c.timeout != 120*time.Second {
		t.Errorf("timeout = %v, want clamp up to 120s", c.timeout)
	}
	if c := New(Config{TimeoutSeconds: 200}); c.timeout != 200*time.Second {
		t.Errorf("timeout = %v, want 200s (explicit values above the default are kept)", c.timeout)
	}
}
