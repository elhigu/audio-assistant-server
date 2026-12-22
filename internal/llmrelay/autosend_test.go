package llmrelay

import (
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"audioserver/internal/events"
	"audioserver/internal/stt"
)

// Tests for the LLM auto-send worker: a bus subscriber that queues
// speech_detected transcripts and POSTs them, one at a time, to the
// configured OpenAI-compatible server. Hermetic — httptest only, the LAN
// LM Studio (127.0.0.1:1234) is never contacted.

// logCapture records slog output so tests can assert on the worker's log
// lines (reply text, drop warnings, upstream errors).
type logCapture struct {
	mu    sync.Mutex
	lines []string
}

func (h *logCapture) record(line string) {
	h.mu.Lock()
	h.lines = append(h.lines, line)
	h.mu.Unlock()
}

func (h *logCapture) contains(substr string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, l := range h.lines {
		if strings.Contains(l, substr) {
			return true
		}
	}
	return false
}

// capturingHandler adapts logCapture to slog.Handler.
type capturingHandler struct{ cap *logCapture }

func (c capturingHandler) Enabled(context.Context, slog.Level) bool { return true }
func (c capturingHandler) Handle(_ context.Context, r slog.Record) error {
	var b strings.Builder
	b.WriteString(r.Level.String())
	b.WriteString(" ")
	b.WriteString(r.Message)
	r.Attrs(func(a slog.Attr) bool {
		b.WriteString(" ")
		b.WriteString(a.Key)
		b.WriteString("=")
		b.WriteString(a.Value.String())
		return true
	})
	c.cap.record(b.String())
	return nil
}
func (c capturingHandler) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c capturingHandler) WithGroup(string) slog.Handler      { return c }

// captureLogs installs a capturing slog default handler for the duration
// of t (the worker logs through slog.Default).
func captureLogs(t *testing.T) *logCapture {
	t.Helper()
	h := &logCapture{}
	old := slog.Default()
	slog.SetDefault(slog.New(capturingHandler{cap: h}))
	t.Cleanup(func() { slog.SetDefault(old) })
	return h
}

func strPtr(s string) *string { return &s }

// speechEvent builds a speech_detected event carrying the transcript.
func speechEvent(transcript string) events.Event {
	return events.Event{EventType: "speech_detected", Transcription: &transcript}
}

// speechEventSeg builds a speech_detected event carrying the transcript
// AND the utterance's wyoming segment id (Metadata["seg"]) — the identity
// the streamer pairs sealed exchanges with (never arrival order).
func speechEventSeg(transcript, seg string) events.Event {
	e := speechEvent(transcript)
	e.Metadata = map[string]any{"seg": seg}
	return e
}

// completionUpstream answers every request with the given assistant reply
// and records each decoded request body on got.
func completionUpstream(t *testing.T, reply string) (*httptest.Server, <-chan decodedUpstream, func() int64) {
	t.Helper()
	got := make(chan decodedUpstream, 16)
	var count atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode auto-sent body: %v", err)
		}
		d.RawPath = r.URL.Path
		d.RawMethod = r.Method
		// Count BEFORE handing the request to the test: waitDecoded can
		// observe the send and read the counter before the handler's
		// next statement runs.
		count.Add(1)
		got <- d
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"` + reply + `"}}]}`))
	}))
	t.Cleanup(srv.Close)
	return srv, got, count.Load
}

func waitDecoded(t *testing.T, got <-chan decodedUpstream) decodedUpstream {
	t.Helper()
	select {
	case d := <-got:
		return d
	case <-time.After(5 * time.Second):
		t.Fatal("upstream never received the auto-sent request")
		return decodedUpstream{}
	}
}

// happy path: publishing speech_detected with a transcript results in
// EXACTLY ONE upstream POST with the pinned body shape (single user
// message, stream false, model omitted when empty) and the reply logged.
func TestAutoSender_HappyPath_OnePostPinnedBodyReplyLogged(t *testing.T) {
	cap := captureLogs(t)
	srv, got, attempts := completionUpstream(t, "pong from lm studio")

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hello jarvis"))

	d := waitDecoded(t, got)
	if d.RawMethod != http.MethodPost {
		t.Errorf("upstream method = %q, want POST", d.RawMethod)
	}
	if d.RawPath != "/chat/completions" {
		t.Errorf("upstream path = %q, want /chat/completions", d.RawPath)
	}
	if d.RawModel != nil {
		t.Errorf("model key present (%q), want omitted when cfg.Model is empty", *d.RawModel)
	}
	if d.RawStream == nil || *d.RawStream != false {
		t.Errorf("stream = %v, want false (auto-send never streams)", d.RawStream)
	}
	want := []map[string]string{{"role": "user", "content": "hello jarvis"}}
	if len(d.Messages) != len(want) ||
		d.Messages[0]["role"] != want[0]["role"] ||
		d.Messages[0]["content"] != want[0]["content"] {
		t.Errorf("messages = %+v, want %+v", d.Messages, want)
	}

	deadline := time.Now().Add(5 * time.Second)
	for !cap.contains("pong from lm studio") {
		if time.Now().After(deadline) {
			t.Fatal("reply was never logged")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if n := attempts(); n != 1 {
		t.Errorf("upstream attempts = %d, want exactly 1", n)
	}
}

// The reply is truncated to ~500 chars in the log line.
func TestAutoSender_ReplyTruncatedInLog(t *testing.T) {
	cap := captureLogs(t)
	reply := strings.Repeat("a", 500) + "TAILNEVER"
	srv, got, _ := completionUpstream(t, reply)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hi"))
	waitDecoded(t, got)

	deadline := time.Now().Add(5 * time.Second)
	for !cap.contains(strings.Repeat("a", 500)) {
		if time.Now().After(deadline) {
			t.Fatal("truncated reply prefix was never logged")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if cap.contains("TAILNEVER") {
		t.Error("log line contains the untruncated reply tail")
	}
}

// filters: nil transcript, empty, blank-after-trim, the fallback label,
// and non-speech_detected events produce NO upstream call. Proven
// deterministically: the worker is serial, so once the VALID transcript
// published last has been processed, any unfiltered earlier event would
// already have reached upstream too.
func TestAutoSender_FilteredEvents_NoUpstream(t *testing.T) {
	srv, got, attempts := completionUpstream(t, "ok")

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	blank := "   "
	bus.Publish(events.Event{EventType: "speech_detected"}) // nil transcript
	bus.Publish(speechEvent(""))                            // empty
	bus.Publish(speechEvent(blank))                         // blank after trim
	bus.Publish(speechEvent(stt.FallbackTranscript))        // fallback label
	bus.Publish(events.Event{EventType: "wakeword_detected", Transcription: strPtr("ignored")})
	bus.Publish(speechEvent("valid transcript"))

	d := waitDecoded(t, got)
	if len(d.Messages) != 1 || d.Messages[0]["content"] != "valid transcript" {
		t.Errorf("messages = %+v, want exactly the valid transcript", d.Messages)
	}
	if n := attempts(); n != 1 {
		t.Errorf("upstream attempts = %d, want 1 (every filtered event must produce no call)", n)
	}
}

// queue full: the subscriber returns IMMEDIATELY (never blocks the
// synchronous Publish), the message is dropped, and a warn is logged with
// a running drop counter. The queue depth is shrunk via the injectable
// package var (like maxRelayBodyBytes) and the worker is held busy by a
// gated upstream so the drop is deterministic.
func TestAutoSender_QueueFull_DropsWarnsNeverBlocks(t *testing.T) {
	old := autoSendQueueDepth
	autoSendQueueDepth = 1
	t.Cleanup(func() { autoSendQueueDepth = old })
	cap := captureLogs(t)

	gate := make(chan struct{})
	started := make(chan struct{}, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case started <- struct{}{}:
		default:
		}
		select {
		case <-gate:
		case <-r.Context().Done():
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(func() {
		close(gate)
		srv.Close()
	})

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	// #1: the worker picks it up and blocks on the gated upstream — the
	// queue is now empty and the worker busy.
	bus.Publish(speechEvent("one"))
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("worker never reached the upstream")
	}

	// #2: fills the depth-1 queue.
	bus.Publish(speechEvent("two"))

	// #3: the queue is full — Publish MUST return immediately and the
	// event must be dropped with a warn.
	pubDone := make(chan struct{})
	go func() {
		defer close(pubDone)
		bus.Publish(speechEvent("three"))
	}()
	select {
	case <-pubDone:
	case <-time.After(2 * time.Second):
		t.Fatal("subscriber blocked the publisher — non-blocking queue send violated")
	}

	if n := s.drops.Load(); n != 1 {
		t.Errorf("drop counter = %d, want 1", n)
	}
	if !cap.contains("queue full") {
		t.Error("no warn logged for the dropped transcript")
	}
}

// upstream error: logged as ERROR, exactly one attempt, never retried.
func TestAutoSender_UpstreamError_LogsErrorNoRetry(t *testing.T) {
	cap := captureLogs(t)
	var count int64
	var mu sync.Mutex
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		count++
		mu.Unlock()
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	s.Start()
	t.Cleanup(s.Stop)

	bus.Publish(speechEvent("hi"))

	deadline := time.Now().Add(5 * time.Second)
	for {
		mu.Lock()
		n := count
		mu.Unlock()
		if n >= 1 && cap.contains("llm auto-send") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("upstream error was never logged")
		}
		time.Sleep(5 * time.Millisecond)
	}
	time.Sleep(100 * time.Millisecond) // no-retry window
	mu.Lock()
	n := count
	mu.Unlock()
	if n != 1 {
		t.Errorf("upstream attempts = %d, want exactly 1 (no retries)", n)
	}
}

// shutdown: Stop() while the worker is mid-request aborts the in-flight
// upstream call and joins the worker without panic or goroutine leak.
func TestAutoSender_Stop_AbortsInFlight_NoGoroutineLeak(t *testing.T) {
	started := make(chan struct{})
	upstreamDone := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Drain the request body first: net/http only starts the connection's
		// background read (which detects the client closing and cancels
		// r.Context()) once the body hits EOF — same reasoning as
		// TestHandler_ClientCancel_CancelsUpstream in relay_test.go.
		_, _ = io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done() // blocks until Stop cancels the request context
		close(upstreamDone)
	}))
	t.Cleanup(srv.Close)

	bus := events.NewBus()
	s := NewAutoSender(enabledCfg(srv.URL), bus)
	// Baseline AFTER the httptest server exists (its own goroutines are not
	// the leak under test) and BEFORE the worker spawns.
	baseline := runtime.NumGoroutine()
	s.Start()

	bus.Publish(speechEvent("hi"))
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("worker never reached the upstream")
	}

	done := make(chan struct{})
	go func() {
		defer close(done)
		s.Stop()
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Stop() did not complete — worker did not abort the in-flight request")
	}

	// The upstream handler observed the cancellation (no orphaned work).
	select {
	case <-upstreamDone:
	case <-time.After(5 * time.Second):
		t.Fatal("upstream context was not cancelled by Stop()")
	}

	// The worker goroutine is gone: goroutine count returns to baseline.
	deadline := time.Now().Add(5 * time.Second)
	for runtime.NumGoroutine() > baseline {
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: %d after Stop, baseline %d", runtime.NumGoroutine(), baseline)
		}
		time.Sleep(10 * time.Millisecond)
	}

	// Stop is idempotent and safe after an unsubscribe.
	s.Stop()
}

// Stop without Start is safe (no panic): the worker was never spawned and
// the bus subscription was never registered.
func TestAutoSender_StopWithoutStart_Safe(t *testing.T) {
	s := NewAutoSender(enabledCfg("http://127.0.0.1:1"), events.NewBus())
	s.Stop()
}
