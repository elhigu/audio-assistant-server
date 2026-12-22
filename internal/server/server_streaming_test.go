package server

// Task 7 wiring tests: the Hermes streaming sender selection (enabled &&
// auto_send && stream_pieces + resolvable key + configured base_url), the
// single-warn fallback to the plain AutoSender path, the >= 300 s timeout
// clamp, the AutoSender suppression, and the combined wyoming sink
// (holder first, streamer second). Everything is hermetic: the fake Hermes
// gateway is an httptest server on loopback and the fake wyoming STT server
// is loopback-only — never a LAN host. The API key values used here are
// test-local fakes and never touch the real environment.

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/hermes"
	"audioserver/internal/llmrelay"
	"audioserver/internal/stt"
)

// ------------------------------------------------------------------ fakes

// streamingTestKey is the test-local fake key written into the temp env
// file. It is never a real secret and only ever travels into the fake
// gateway's Authorization header, where the wiring tests assert it.
const streamingTestKey = "stream-test-key"

const streamingFallbackMsg = "Hermes streaming disabled; falling back to AutoSender path"

// streamingEnvFile writes a minimal env file holding ONLY API_SERVER_KEY
// (the resolver's single key) and neutralizes the HERMES_API_KEY process
// env override so the file is the deterministic source. The tests ALWAYS
// point EnvFile at a temp path — the real ~/hermes.env is never read.
func streamingEnvFile(t *testing.T, key string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "hermes.env")
	if err := os.WriteFile(p, []byte("# test env\nAPI_SERVER_KEY="+key+"\n"), 0o600); err != nil {
		t.Fatalf("write env file: %v", err)
	}
	t.Setenv("HERMES_API_KEY", "") // empty = the override does not fire
	return p
}

// hermesRequest is one request the fake gateway saw.
type hermesRequest struct {
	method string
	path   string
	auth   string
	body   map[string]any
}

// fakeHermes is a loopback httptest stand-in for the Hermes gateway: it
// records every request and answers the run lifecycle with canned 2xx
// payloads (202 + run_id on POST /runs, 200 elsewhere). It never contacts
// anything outside the test process.
type fakeHermes struct {
	url  string
	mu   sync.Mutex
	reqs []hermesRequest
	// gate, once set BEFORE any request arrives, blocks every handler
	// after the record — the slow-agent stand-in. It releases on close or
	// on the client's cancelled request context (the streamer's stopCtx).
	gate chan struct{}
}

func newFakeHermes(t *testing.T) *fakeHermes {
	t.Helper()
	f := &fakeHermes{}
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.mu.Lock()
		f.reqs = append(f.reqs, hermesRequest{
			method: r.Method,
			path:   r.URL.Path,
			auth:   r.Header.Get("Authorization"),
			body:   body,
		})
		f.mu.Unlock()
		if f.gate != nil {
			select {
			case <-f.gate:
			case <-r.Context().Done():
				return
			}
		}
		w.Header().Set("Content-Type", "application/json")
		switch {
		case r.Method == http.MethodPost && r.URL.Path == "/runs":
			w.WriteHeader(http.StatusAccepted)
			_ = json.NewEncoder(w).Encode(map[string]any{"run_id": "run-1"})
		case strings.HasSuffix(r.URL.Path, "/steer"), strings.HasSuffix(r.URL.Path, "/stop"):
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("{}"))
		case r.Method == http.MethodGet && strings.HasPrefix(r.URL.Path, "/runs/"):
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{"status": "completed", "output": "ok"})
		case r.URL.Path == "/chat/completions":
			w.WriteHeader(http.StatusOK)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"choices": []any{map[string]any{"message": map[string]any{"role": "assistant", "content": "ok"}}},
			})
		default:
			w.WriteHeader(http.StatusNotFound)
			_, _ = w.Write([]byte("{}"))
		}
	})
	ts := httptest.NewServer(mux)
	t.Cleanup(ts.Close)
	f.url = ts.URL
	return f
}

func (f *fakeHermes) requests() []hermesRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]hermesRequest(nil), f.reqs...)
}

// waitForRun polls (bounded) until a POST /runs carrying wantInput has
// been recorded, then returns it.
func (f *fakeHermes) waitForRun(t *testing.T, wantInput string) hermesRequest {
	t.Helper()
	var found hermesRequest
	waitFor(t, "Hermes run request with input "+fmt.Sprintf("%q", wantInput), func() bool {
		for _, r := range f.requests() {
			if r.method == http.MethodPost && r.path == "/runs" {
				if got, _ := r.body["input"].(string); got == wantInput {
					found = r
					return true
				}
			}
		}
		return false
	})
	return found
}

// waitFor polls cond until it is true or the 5 s deadline passes.
func waitFor(t *testing.T, desc string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		if cond() {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", desc)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// logCapture is a slog.Handler that records every entry for the fallback
// warnings ("logged once", reason strings, and the secrets-never-logged
// assertions).
type logCapture struct {
	mu    sync.Mutex
	lines []logLine
}

type logLine struct {
	level slog.Level
	msg   string
	attrs map[string]string
}

func (c *logCapture) Enabled(context.Context, slog.Level) bool { return true }

func (c *logCapture) Handle(_ context.Context, r slog.Record) error {
	line := logLine{level: r.Level, msg: r.Message, attrs: map[string]string{}}
	r.Attrs(func(a slog.Attr) bool {
		line.attrs[a.Key] = fmt.Sprint(a.Value.Any())
		return true
	})
	c.mu.Lock()
	c.lines = append(c.lines, line)
	c.mu.Unlock()
	return nil
}

func (c *logCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *logCapture) WithGroup(string) slog.Handler      { return c }

func (c *logCapture) count(msg string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for _, l := range c.lines {
		if l.msg == msg {
			n++
		}
	}
	return n
}

func (c *logCapture) reasonFor(msg string) (string, int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	reason, n := "", 0
	for _, l := range c.lines {
		if l.msg == msg {
			n++
			reason = l.attrs["reason"]
		}
	}
	return reason, n
}

// allText is every captured message + attribute value concatenated — the
// haystack the "no key material in logs" assertions search.
func (c *logCapture) allText() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	var b strings.Builder
	for _, l := range c.lines {
		b.WriteString(l.msg)
		for k, v := range l.attrs {
			b.WriteString(" ")
			b.WriteString(k)
			b.WriteString("=")
			b.WriteString(v)
		}
	}
	return b.String()
}

// buildCaptured builds a server over testConfig(+mutate) with the capture
// handler installed AROUND Build (the selection runs inside Build), then
// restores the default logger and registers Shutdown.
func buildCaptured(t *testing.T, mutate func(*config.Config)) (*Server, *logCapture) {
	t.Helper()
	cap := &logCapture{}
	prev := slog.Default()
	slog.SetDefault(slog.New(cap))
	cfg := testConfig()
	if mutate != nil {
		mutate(cfg)
	}
	srv, err := Build(cfg)
	slog.SetDefault(prev)
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	t.Cleanup(srv.Shutdown)
	return srv, cap
}

// streamingConfig turns the test config into the fully-configured streaming
// state: relay on, auto-send on, stream pieces on, fake gateway, temp env
// file with the test key.
func streamingConfig(t *testing.T, fake *fakeHermes, mutate func(*config.Config)) func(*config.Config) {
	t.Helper()
	env := streamingEnvFile(t, streamingTestKey)
	return func(cfg *config.Config) {
		cfg.LLM.Enabled = true
		cfg.LLM.AutoSend = true
		cfg.LLM.StreamPieces = true
		cfg.LLM.BaseURL = "http://127.0.0.1:1" // closed loopback: the relay is never used here
		cfg.LLM.Hermes.BaseURL = fake.url
		cfg.LLM.Hermes.Model = "test-model"
		cfg.LLM.Hermes.EnvFile = env
		if mutate != nil {
			mutate(cfg)
		}
	}
}

// ------------------------------------------------------------------- tests

// TestBuild_StreamingGate_StreamPiecesOff_KeepsPlainAutoSender pins the
// selection gate: streaming needs enabled && auto_send && stream_pieces.
// With stream_pieces OFF, everything else configured (key resolvable,
// base_url set), the server keeps EXACTLY the existing behavior: a plain
// (unsuppressed) AutoSender that sends, and no streamer/recorder.
func TestBuild_StreamingGate_StreamPiecesOff_KeepsPlainAutoSender(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.StreamPieces = false
	}))
	if srv.streamer != nil {
		t.Error("streamer constructed with stream_pieces off — gate must include stream_pieces")
	}
	if srv.Telemetry() != nil {
		t.Error("Telemetry() non-nil with streaming off")
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil with llm.enabled && auto_send — existing behavior must be kept")
	}
	// The plain sender really sends: a published transcript reaches the
	// worker (the closed-port attempt fails fast locally and is logged;
	// SentCount pins ATTEMPTS, incremented before the POST).
	transcript := "gate check transcript"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	waitFor(t, "plain AutoSender attempt", func() bool {
		return srv.autoSend.Status().SentCount == 1
	})
	if len(fake.requests()) != 0 {
		t.Error("fake Hermes gateway received a request with streaming off")
	}
}

// TestBuild_StreamingOn_SuppressesAutoSend_StartsStreamer pins the happy
// path: with streaming selected, the streamer is built and started, the
// recorder is exposed via Telemetry(), and the AutoSender is SUPPRESSED —
// a published transcript reaches Hermes (one POST /runs with the raw
// transcript, steer mode's no-active-run finalize) and produces NO
// auto-send attempt.
func TestBuild_StreamingOn_SuppressesAutoSend_StartsStreamer(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, nil))

	if srv.streamer == nil {
		t.Fatal("streamer nil with streaming fully configured")
	}
	if srv.Telemetry() == nil {
		t.Error("Telemetry() nil with streaming on")
	}
	if srv.streamer.Mode() != llmrelay.ModeSteer {
		t.Errorf("streamer mode = %q, want steer (the pinned default for empty send_mode)", srv.streamer.Mode())
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil with streaming on — the suppressed worker still backs the TUI status seam")
	}

	// The no-run steer close reaches the gateway framed: the steer preamble
	// over the "[FINAL] "-marked transcript.
	transcript := "turn the lights on please"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})

	req := fake.waitForRun(t, llmrelay.SteerStartInput(llmrelay.FinalInput(transcript)))
	if req.auth != "Bearer "+streamingTestKey {
		t.Errorf("run request Authorization = %q, want the Bearer key from the env file", req.auth)
	}
	if got, _ := req.body["session_id"].(string); got != "audio-server-voice" {
		t.Errorf("run request session_id = %q, want the config default", got)
	}
	// Suppression: the transcript that just reached Hermes produced NO
	// auto-send attempt (a plain sender would have queued and attempted).
	if n := srv.autoSend.Status().SentCount; n != 0 {
		t.Errorf("auto-send SentCount = %d with streaming on, want 0 (suppressed)", n)
	}
}

// TestBuild_StreamingOn_AgentReplyReachesEventStore pins the production
// wiring: the streamer's EventRecorder is the events Store, so an
// agent_reply published by the streamer is recorded (record-then-publish)
// and shows up in the store the TUI event list renders — the reply is no
// longer bus-only/invisible. Batch mode keeps the flow to one chat
// exchange (the fake's /runs answer completes with output "ok"); the
// steer-mode
// finalize path is covered by the llmrelay unit tests.
func TestBuild_StreamingOn_AgentReplyReachesEventStore(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.SendMode = string(llmrelay.ModeBatch)
	}))
	if srv.streamer == nil {
		t.Fatal("streamer nil with streaming fully configured")
	}

	transcript := "turn the lights on please"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})

	waitFor(t, "agent_reply recorded in the event store", func() bool {
		for _, e := range srv.Store.RecentEventsNewestFirst(50) {
			if e.EventType == "agent_reply" && e.Transcription != nil && *e.Transcription == "ok" {
				return true
			}
		}
		return false
	})
}

// TestBuild_StreamingOn_KeyMissing_FallsBackWithSingleWarn pins Review
// Focus #4 (first half): an unresolvable key at startup degrades ONCE to
// the plain AutoSender path — a single Warn naming the reason, no retry
// storm, no crash, and no key material anywhere in the logs.
func TestBuild_StreamingOn_KeyMissing_FallsBackWithSingleWarn(t *testing.T) {
	fake := newFakeHermes(t)
	missing := filepath.Join(t.TempDir(), "no-such-hermes.env")
	srv, cap := buildCaptured(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.Hermes.EnvFile = missing
	}))

	if srv.streamer != nil || srv.Telemetry() != nil {
		t.Error("streamer/recorder constructed despite the missing key — fallback must clear them")
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil on the fallback path — the plain worker must be wired")
	}
	if reason, n := cap.reasonFor(streamingFallbackMsg); n != 1 || reason != "api key not found" {
		t.Errorf("fallback warn = (%d, reason %q), want exactly 1 with reason %q", n, reason, "api key not found")
	}
	if text := cap.allText(); strings.Contains(text, streamingTestKey) {
		t.Error("captured logs contain key material — secrets must never be logged")
	}

	// The fallback sender is plain: it sends.
	transcript := "fallback path check"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	waitFor(t, "fallback AutoSender attempt", func() bool {
		return srv.autoSend.Status().SentCount == 1
	})
	if len(fake.requests()) != 0 {
		t.Error("fake Hermes gateway received a request on the fallback path")
	}
}

// TestBuild_StreamingOn_BaseURLEmpty_FallsBackWithSingleWarn pins Review
// Focus #4 (second half): a resolvable key but an unconfigured hermes
// base_url is the "not configured" state — the same clean single-warn
// fallback with its own reason string.
func TestBuild_StreamingOn_BaseURLEmpty_FallsBackWithSingleWarn(t *testing.T) {
	fake := newFakeHermes(t)
	srv, cap := buildCaptured(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.Hermes.BaseURL = ""
	}))

	if srv.streamer != nil || srv.Telemetry() != nil {
		t.Error("streamer/recorder constructed with an empty hermes base_url")
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil on the fallback path — the plain worker must be wired")
	}
	if reason, n := cap.reasonFor(streamingFallbackMsg); n != 1 || reason != "hermes.base_url not configured" {
		t.Errorf("fallback warn = (%d, reason %q), want exactly 1 with reason %q", n, reason, "hermes.base_url not configured")
	}
	// The key resolved fine here — it must STILL never surface in logs.
	if text := cap.allText(); strings.Contains(text, streamingTestKey) {
		t.Error("captured logs contain key material — secrets must never be logged")
	}

	transcript := "base url fallback check"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	waitFor(t, "fallback AutoSender attempt", func() bool {
		return srv.autoSend.Status().SentCount == 1
	})
}

// TestBuild_StreamingOn_ClampsHermesTimeout pins the doc §6 clamp: the
// client's per-request timeout is max(timeout_seconds, 300) seconds, and
// the resolved BaseURL/Model/SessionID/APIKey travel into the client
// Config. The buildHermesClient seam captures the resolved Config.
func TestBuild_StreamingOn_ClampsHermesTimeout(t *testing.T) {
	cases := []struct {
		name       string
		configured int
		want       time.Duration
	}{
		{"below the floor clamps up", 10, 300 * time.Second},
		{"zero clamps up", 0, 300 * time.Second},
		{"at the floor passes through", 300, 300 * time.Second},
		{"above the floor passes through", 600, 600 * time.Second},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			fake := newFakeHermes(t)
			prev := buildHermesClient
			t.Cleanup(func() { buildHermesClient = prev })
			var got hermes.Config
			buildHermesClient = func(c hermes.Config) *hermes.Client {
				got = c
				return hermes.New(c)
			}
			srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
				cfg.LLM.Hermes.TimeoutSeconds = tc.configured
			}))
			if srv.streamer == nil {
				t.Fatal("streamer nil — selection should have won")
			}
			if got.Timeout != tc.want {
				t.Errorf("client timeout = %v, want %v (configured %d)", got.Timeout, tc.want, tc.configured)
			}
			if got.BaseURL != fake.url || got.Model != "test-model" {
				t.Errorf("client BaseURL/Model = %q/%q, want %q/test-model", got.BaseURL, got.Model, fake.url)
			}
			if got.SessionID != "audio-server-voice" {
				t.Errorf("client SessionID = %q, want the config default", got.SessionID)
			}
			if got.APIKey != streamingTestKey {
				t.Error("client APIKey is not the resolved env-file key")
			}
		})
	}
}

// TestBuild_StreamingOn_ModeResolution pins that the configured send_mode
// flows into the streamer, that an empty mode resolves to steer, and that
// an out-of-band invalid value (Build receives the config directly —
// config.Load would have rejected it) degrades to steer instead of
// failing the build.
func TestBuild_StreamingOn_ModeResolution(t *testing.T) {
	cases := []struct {
		configured string
		want       llmrelay.SendMode
	}{
		{"batch", llmrelay.ModeBatch},
		{"cumulative", llmrelay.ModeCumulative},
		{"steer", llmrelay.ModeSteer},
		{"", llmrelay.ModeSteer},
		{"turbo", llmrelay.ModeSteer},
	}
	for _, tc := range cases {
		t.Run("mode_"+tc.configured, func(t *testing.T) {
			fake := newFakeHermes(t)
			srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
				cfg.LLM.SendMode = tc.configured
			}))
			if srv.streamer == nil {
				t.Fatal("streamer nil — selection should have won")
			}
			if got := srv.streamer.Mode(); got != tc.want {
				t.Errorf("streamer mode = %q, want %q (configured %q)", got, tc.want, tc.configured)
			}
		})
	}
}

// TestComposePartialSink_Off_HolderOnly pins the sink when streaming is
// off: the composition collapses to exactly the holder's Set — the
// pre-streaming behavior, byte for byte.
func TestComposePartialSink_Off_HolderOnly(t *testing.T) {
	holder := &sttStreamStatus{}
	sink := composePartialSink(holder, nil)
	sink("seg-1", "kuulen")
	if text, ok := holder.Latest(); !ok || text != "kuulen" {
		t.Errorf("holder after sink = (%q, %v), want (\"kuulen\", true)", text, ok)
	}
	sink("seg-1", "")
	if text, ok := holder.Latest(); ok || text != "" {
		t.Errorf("holder after empty sink = (%q, %v), want (\"\", false)", text, ok)
	}
}

// TestBuild_StreamingSink_EndToEnd_PartialsReachHolderAndStreamer pins the
// sink composition through the REAL wyoming chain: with streaming on, each
// transcript-chunk partial goes to BOTH the TUI holder (display first) and
// the streamer (streamer second) — two cumulative snapshots lock the first
// three words and the steer mode's first throttled release starts a Hermes
// run with exactly those locked words, while the holder still shows the
// live partial and clears on the terminal Finish. Partials never touch the
// events bus.
func TestBuild_StreamingSink_EndToEnd_PartialsReachHolderAndStreamer(t *testing.T) {
	fake := newFakeHermes(t)
	chunk1 := "alpha beta gamma delta epsilon zeta"
	chunk2 := "alpha beta gamma delta epsilon zeta eta theta"
	fc := newFullchainFake(t, "", []string{chunk1, chunk2}, chunk2+" end", false)

	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.STT.Mode = stt.ModeFallback
		cfg.STT.WyomingURL = fc.url
		cfg.STT.WyomingTimeoutSeconds = 10
	}))
	if srv.sttStream == nil {
		t.Fatal("sttStream holder not wired with wyoming configured")
	}

	sess, err := srv.wyomingStreams.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	sess.Feed(bytes.Repeat([]byte{0x11}, 1024))

	select {
	case <-fc.chunksDone:
	case <-time.After(5 * time.Second):
		t.Fatal("fake wyoming server never emitted the cumulative chunks")
	}

	// The holder saw the latest partial through the combined sink (the
	// streamer receives its OnPartial second — polled: the reader goroutine
	// processes the chunks while this test polls).
	waitFor(t, "holder to show the latest partial", func() bool {
		text, ok := srv.sttStream.Latest()
		return ok && text == chunk2
	})

	// The streamer received the locked words: two cumulative snapshots
	// lock the first three (6-word common prefix minus the 3-word margin)
	// and the steer mode's first release starts the run with them folded
	// into the session-opening framing preamble.
	req := fake.waitForRun(t, llmrelay.SteerStartInput("alpha beta gamma"))
	if req.auth != "Bearer "+streamingTestKey {
		t.Errorf("run request Authorization = %q, want the Bearer key", req.auth)
	}

	// The suppressed AutoSender saw nothing: partials are not transcripts,
	// and the close has not happened yet.
	if n := srv.autoSend.Status().SentCount; n != 0 {
		t.Errorf("auto-send SentCount = %d on the streaming path, want 0", n)
	}

	fc.unblock() // let the final transcript through
	done := make(chan error, 1)
	go func() {
		text, err := sess.Finish(context.Background())
		if err == nil && text != chunk2+" end" {
			err = fmt.Errorf("Finish transcript = %q, want %q", text, chunk2+" end")
		}
		done <- err
	}()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("Finish: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Finish never returned after the final transcript")
	}
	// The terminal clear still works through the combined sink: the holder
	// goes dark exactly when the utterance ends.
	if text, ok := srv.sttStream.Latest(); ok || text != "" {
		t.Errorf("holder after terminal Finish = (%q, %v), want (\"\", false)", text, ok)
	}
}

// ---------------------------------------------------------------- Task 9

// TestTUI_SendModeSeams_Wiring pins the Task-9 dashboard wiring: the
// send-mode seams are nil when streaming is off (no streamer — the LLM panel
// renders no mode line and the 'm' key is a no-op) and, when streaming is
// on, read the live mode and cycle it through the pinned
// batch → steer → cumulative → batch order. Hermetic: the streamer talks to
// the loopback fake gateway, and no event is published so no request fires.
func TestTUI_SendModeSeams_Wiring(t *testing.T) {
	// Streaming off (defaults: auto_send/stream_pieces false, hermes
	// base_url empty): both seams nil.
	off := newServer(t, nil)
	if off.streamer != nil {
		t.Fatal("streamer constructed with streaming off — gate must clear it")
	}
	sendMode, cycle := tuiSendModeSeams(off)
	if sendMode != nil || cycle != nil {
		t.Error("send-mode seams must be nil with streaming off")
	}

	// Streaming on: the seams read + cycle the streamer's mode.
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, nil))
	if srv.streamer == nil {
		t.Fatal("streamer nil with streaming on")
	}
	sendMode, cycle = tuiSendModeSeams(srv)
	if sendMode == nil || cycle == nil {
		t.Fatal("send-mode seams nil with streaming on")
	}
	if got := sendMode(); got != string(llmrelay.ModeSteer) {
		t.Errorf("SendMode() = %q, want steer (the pinned default)", got)
	}
	for _, want := range []llmrelay.SendMode{
		llmrelay.ModeCumulative, // steer → cumulative
		llmrelay.ModeBatch,      // cumulative → batch
		llmrelay.ModeSteer,      // batch → steer
	} {
		cycle()
		if got := sendMode(); got != string(want) {
			t.Errorf("after cycle SendMode() = %q, want %q", got, want)
		}
	}
	// The cycle never touched the network (no event was published).
	if n := len(fake.requests()); n != 0 {
		t.Errorf("fake Hermes gateway saw %d requests while cycling the mode, want 0", n)
	}
}
