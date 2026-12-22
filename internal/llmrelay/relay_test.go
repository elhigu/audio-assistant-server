package llmrelay

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"audioserver/internal/config"
)

// Tests for the LLM relay (Task 11). The Python oracle has NO LLM relay
// service — this endpoint is a Go-rewrite addition pinned by task-11-brief.
// Every test uses httptest only; the LAN LM Studio (127.0.0.1:1234) is
// never contacted.

const (
	chunk1 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n"
	chunk2 = "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\n\n"
	chunk3 = "data: [DONE]\n\n"
)

// newRelay wraps Handler in an httptest server (the relay itself).
func newRelay(t *testing.T, cfg config.LLMConfig, client *http.Client) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(Handler(cfg, client))
	t.Cleanup(srv.Close)
	return srv
}

// enabledCfg returns a config pointing BaseURL at the given upstream server.
func enabledCfg(baseURL string) config.LLMConfig {
	return config.LLMConfig{Enabled: true, BaseURL: baseURL}
}

func postJSON(t *testing.T, relay *httptest.Server, body string) *http.Response {
	t.Helper()
	resp, err := relay.Client().Post(relay.URL, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("relay request failed: %v", err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

func exactBody(t *testing.T, resp *http.Response, want string) {
	t.Helper()
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read relay response body: %v", err)
	}
	if string(got) != want {
		t.Errorf("relay body = %q, want exactly %q", got, want)
	}
}

// (a) disabled → 503 + exact body, and upstream is never contacted.
func TestHandler_Disabled_503ExactBody_NoUpstream(t *testing.T) {
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, config.LLMConfig{Enabled: false, BaseURL: upstream.URL}, nil)
	resp := postJSON(t, relay, `{"text":"hello"}`)

	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("status = %d, want 503", resp.StatusCode)
	}
	exactBody(t, resp, `{"error":"llm relay disabled"}`)
	if count.Load() != 0 {
		t.Errorf("upstream attempts = %d, want 0 (disabled relay must not call upstream)", count.Load())
	}
}

// (b) streaming relay: upstream emits 3 SSE chunks with flushes and pauses
// between them; the client must receive each chunk AS IT ARRIVES (per-chunk
// delivery through a channel + arrival-order/timing assertions), not as one
// buffered blob at the end.
func TestHandler_Streaming_RelaysChunksInOrderAsTheyArrive(t *testing.T) {
	const pause = 80 * time.Millisecond
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, ok := w.(http.Flusher)
		if !ok {
			t.Error("upstream httptest server lacks Flusher")
			return
		}
		for _, c := range []string{chunk1, chunk2, chunk3} {
			if _, err := w.Write([]byte(c)); err != nil {
				return
			}
			flusher.Flush()
			time.Sleep(pause)
		}
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)
	// "stream" omitted → default true.
	resp := postJSON(t, relay, `{"text":"hi"}`)

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200 (status passthrough)", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		t.Errorf("Content-Type = %q, want text/event-stream (passthrough)", ct)
	}

	// Read incrementally; each read result goes onto a channel WITH its arrival
	// time so the test can prove per-chunk delivery and ordering.
	type arrival struct {
		data string
		at   time.Time
	}
	ch := make(chan arrival, 8)
	go func() {
		defer close(ch)
		buf := make([]byte, 4096)
		for {
			n, err := resp.Body.Read(buf)
			if n > 0 {
				ch <- arrival{data: string(buf[:n]), at: time.Now()}
			}
			if err != nil {
				return
			}
		}
	}()

	want := []string{chunk1, chunk2, chunk3}
	var got []arrival
	deadline := time.After(10 * time.Second)
collect:
	for {
		select {
		case a, ok := <-ch:
			if !ok {
				break collect
			}
			got = append(got, a)
		case <-deadline:
			t.Fatalf("timed out waiting for relayed chunks (got %d)", len(got))
		}
	}

	if len(got) != len(want) {
		t.Fatalf("received %d chunks, want %d (one per upstream SSE chunk)", len(got), len(want))
	}
	for i := range want {
		if got[i].data != want[i] {
			t.Errorf("chunk %d = %q, want %q", i, got[i].data, want[i])
		}
	}
	// Arrival ORDER plus inter-chunk gaps: with an 80ms pause between upstream
	// writes, a buffering (non-flushing) relay would deliver all chunks within
	// microseconds of each other at the end.
	for i := 1; i < len(got); i++ {
		if !got[i].at.After(got[i-1].at) {
			t.Errorf("chunk %d arrived before or with chunk %d (order broken)", i, i-1)
		}
		if gap := got[i].at.Sub(got[i-1].at); gap < pause/3 {
			t.Errorf("gap between chunk %d and chunk %d = %v, want >= %v (chunks must arrive as produced, not buffered)", i, i-1, gap, pause/3)
		}
	}
	if count.Load() != 1 {
		t.Errorf("upstream attempts = %d, want exactly 1", count.Load())
	}
}

// (c) non-stream: passthrough status + body.
func TestHandler_NonStream_PassthroughStatusAndBody(t *testing.T) {
	const body = `{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","content":"Hi there"}}]}`
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)
	resp := postJSON(t, relay, `{"text":"hi","stream":false}`)

	if resp.StatusCode != http.StatusOK {
		t.Errorf("status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", ct)
	}
	exactBody(t, resp, body)
	if count.Load() != 1 {
		t.Errorf("upstream attempts = %d, want exactly 1", count.Load())
	}
}

// (d) upstream 500 → 502 + exact error body, upstream hit EXACTLY once
// (atomic request counter, mirroring internal/stt's no-retry pattern).
func TestHandler_Upstream500_502ExactlyOneAttempt(t *testing.T) {
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte(`{"error":"boom"}`))
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)
	resp := postJSON(t, relay, `{"text":"hi"}`)

	if resp.StatusCode != http.StatusBadGateway {
		t.Errorf("status = %d, want 502", resp.StatusCode)
	}
	exactBody(t, resp, `{"error":"llm upstream error: 500"}`)
	if count.Load() != 1 {
		t.Errorf("upstream attempts = %d, want exactly 1 (no retries)", count.Load())
	}
}

// (d-variant) transport failure (connection refused) → 502 with the error
// text, still exactly one attempt.
func TestHandler_UpstreamUnreachable_502ErrorText(t *testing.T) {
	dead := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	url := dead.URL
	dead.Close() // nothing listens on this address anymore

	relay := newRelay(t, enabledCfg(url), nil)
	resp := postJSON(t, relay, `{"text":"hi"}`)

	if resp.StatusCode != http.StatusBadGateway {
		t.Errorf("status = %d, want 502", resp.StatusCode)
	}
	var errBody struct {
		Error string `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&errBody); err != nil {
		t.Fatalf("decode error body: %v", err)
	}
	if !strings.HasPrefix(errBody.Error, "llm upstream error: ") {
		t.Errorf("error = %q, want prefix %q", errBody.Error, "llm upstream error: ")
	}
	if len(errBody.Error) <= len("llm upstream error: ") {
		t.Errorf("error = %q, want the underlying error text appended", errBody.Error)
	}
}

// (e) malformed request → 400, upstream never contacted.
func TestHandler_MalformedRequest_400(t *testing.T) {
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)

	cases := []struct {
		name string
		body string
		want string // exact error body
	}{
		{"invalid JSON", `{"text":`, `{"error":"invalid JSON body"}`},
		{"missing text", `{"system":"be nice"}`, `{"error":"text is required"}`},
		{"empty text", `{"text":""}`, `{"error":"text is required"}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp := postJSON(t, relay, tc.body)
			if resp.StatusCode != http.StatusBadRequest {
				t.Errorf("status = %d, want 400", resp.StatusCode)
			}
			exactBody(t, resp, tc.want)
		})
	}
	if count.Load() != 0 {
		t.Errorf("upstream attempts = %d, want 0 (invalid requests must not reach upstream)", count.Load())
	}
}

// TestHandler_OverCap_413 pins final-review M3: the relay body is
// size-capped (maxRelayBodyBytes) — an oversized request gets
// 413 "request body too large" and never reaches the upstream, distinct
// from the pinned 400 invalid-JSON envelope that
// TestHandler_MalformedRequest_400 keeps proving for in-cap bodies.
func TestHandler_OverCap_413(t *testing.T) {
	var count atomic.Int64
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
	}))
	t.Cleanup(upstream.Close)

	old := maxRelayBodyBytes
	maxRelayBodyBytes = 64 // shrink the cap so the test is instant
	t.Cleanup(func() { maxRelayBodyBytes = old })

	relay := newRelay(t, enabledCfg(upstream.URL), nil)

	resp := postJSON(t, relay, `{"text":"`+strings.Repeat("x", 200)+`"}`)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Errorf("status = %d, want 413", resp.StatusCode)
	}
	exactBody(t, resp, `{"error":"request body too large"}`)
	if count.Load() != 0 {
		t.Errorf("upstream attempts = %d, want 0 (over-cap requests must not reach upstream)", count.Load())
	}
}

// decodedUpstream is what the mock upstream records of the relayed request.
type decodedUpstream struct {
	RawModel  *string             `json:"model"` // nil = key absent (omitted when empty)
	Messages  []map[string]string `json:"messages"`
	RawStream *bool               `json:"stream"`
	RawPath   string              `json:"-"`
	RawMethod string              `json:"-"`
}

// (f) system + history are forwarded into the messages array, in order:
// system first, then history, then the user text last. Also pins: model key
// OMITTED when cfg.Model is empty, stream default true.
func TestHandler_ForwardsSystemHistoryInMessages(t *testing.T) {
	got := make(chan decodedUpstream, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode relayed body: %v", err)
		}
		d.RawPath = r.URL.Path
		d.RawMethod = r.Method
		got <- d
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)
	resp := postJSON(t, relay, `{
		"text": "current question",
		"system": "you are helpful",
		"history": [
			{"role": "user", "content": "earlier"},
			{"role": "assistant", "content": "an answer"}
		]
	}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	select {
	case d := <-got:
		if d.RawMethod != http.MethodPost {
			t.Errorf("upstream method = %q, want POST", d.RawMethod)
		}
		if d.RawPath != "/chat/completions" {
			t.Errorf("upstream path = %q, want /chat/completions", d.RawPath)
		}
		if d.RawModel != nil {
			t.Errorf("model key present (%q), want omitted when cfg.Model is empty", *d.RawModel)
		}
		if d.RawStream == nil || *d.RawStream != true {
			t.Errorf("stream = %v, want default true when omitted from request", d.RawStream)
		}
		want := []map[string]string{
			{"role": "system", "content": "you are helpful"},
			{"role": "user", "content": "earlier"},
			{"role": "assistant", "content": "an answer"},
			{"role": "user", "content": "current question"},
		}
		if len(d.Messages) != len(want) {
			t.Fatalf("messages = %+v, want %d entries", d.Messages, len(want))
		}
		for i := range want {
			if d.Messages[i]["role"] != want[i]["role"] || d.Messages[i]["content"] != want[i]["content"] {
				t.Errorf("messages[%d] = %+v, want %+v", i, d.Messages[i], want[i])
			}
		}
	case <-time.After(5 * time.Second):
		t.Fatal("upstream never received the relayed request")
	}
}

// Model is forwarded when configured; explicit stream:false reaches upstream.
func TestHandler_ModelAndStreamFalseForwarded(t *testing.T) {
	got := make(chan decodedUpstream, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var d decodedUpstream
		if err := json.NewDecoder(r.Body).Decode(&d); err != nil {
			t.Errorf("upstream could not decode relayed body: %v", err)
		}
		got <- d
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)

	cfg := enabledCfg(upstream.URL)
	cfg.Model = "qwen4-35b"
	relay := newRelay(t, cfg, nil)
	resp := postJSON(t, relay, `{"text":"hi","stream":false}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	select {
	case d := <-got:
		if d.RawModel == nil || *d.RawModel != "qwen4-35b" {
			t.Errorf("model = %v, want %q", d.RawModel, "qwen4-35b")
		}
		if d.RawStream == nil || *d.RawStream != false {
			t.Errorf("stream = %v, want false", d.RawStream)
		}
		want := []map[string]string{{"role": "user", "content": "hi"}}
		if len(d.Messages) != len(want) || d.Messages[0]["role"] != "user" || d.Messages[0]["content"] != "hi" {
			t.Errorf("messages = %+v, want %+v", d.Messages, want)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("upstream never received the relayed request")
	}
}

// BaseURL with a trailing slash must not produce a double slash.
func TestHandler_TrailingSlashBaseURL_SingleSlash(t *testing.T) {
	got := make(chan string, 1)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got <- r.URL.Path
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL+"/"), nil)
	resp := postJSON(t, relay, `{"text":"hi"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	select {
	case p := <-got:
		if p != "/chat/completions" {
			t.Errorf("upstream path = %q, want /chat/completions (no double slash)", p)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("upstream never received the relayed request")
	}
}

// The 120s upstream timeout is pinned as a constant (the signature injects the
// client, so the handler must enforce the bound itself via request context).
func TestUpstreamTimeout_Is120Seconds(t *testing.T) {
	if UpstreamTimeout != 120*time.Second {
		t.Errorf("UpstreamTimeout = %v, want 120s", UpstreamTimeout)
	}
}

// The relay honors client cancellation: if the downstream client disconnects,
// the upstream request context is cancelled (no orphaned work).
func TestHandler_ClientCancel_CancelsUpstream(t *testing.T) {
	started := make(chan struct{})
	upstreamDone := make(chan struct{})
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Drain the request body first: net/http only starts the connection's
		// background read (which detects client disconnects and cancels
		// r.Context()) once the body hits EOF — an unread POST body would
		// blind the server to the relay closing the connection.
		_, _ = io.Copy(io.Discard, r.Body)
		close(started)
		<-r.Context().Done() // upstream blocks until the relay cancels it
		close(upstreamDone)
	}))
	t.Cleanup(upstream.Close)

	relay := newRelay(t, enabledCfg(upstream.URL), nil)
	req, err := http.NewRequest(http.MethodPost, relay.URL, strings.NewReader(`{"text":"hi"}`))
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(req.Context())
	req = req.WithContext(ctx)

	// Do runs in a goroutine: it blocks until the relay answers (or the
	// cancellation tears the connection down), so the test must not wait on
	// it before cancelling.
	done := make(chan error, 1)
	go func() {
		resp, err := relay.Client().Do(req)
		if resp != nil {
			resp.Body.Close()
		}
		done <- err
	}()

	<-started // upstream relay handler is now blocked waiting for a response
	cancel()  // downstream client gives up

	select {
	case err := <-done:
		if err == nil {
			t.Error("client Do returned nil error after cancellation, want context error")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("relay did not tear down the request after client cancellation")
	}

	select {
	case <-upstreamDone:
		// good: relay propagated the cancellation upstream
	case <-time.After(5 * time.Second):
		t.Fatal("upstream context was not cancelled after client disconnect")
	}
}
