package hermes

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// testKey is a fake credential used only in tests; error assertions verify it
// never leaks into an error string.
const testKey = "test-key"

type recordedReq struct {
	method      string
	path        string
	auth        string
	contentType string
	body        []byte
}

type capture struct {
	mu   sync.Mutex
	reqs []recordedReq
}

func (c *capture) add(r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	c.mu.Lock()
	defer c.mu.Unlock()
	c.reqs = append(c.reqs, recordedReq{
		method:      r.Method,
		path:        r.URL.Path,
		auth:        r.Header.Get("Authorization"),
		contentType: r.Header.Get("Content-Type"),
		body:        body,
	})
}

func (c *capture) last(t *testing.T) recordedReq {
	t.Helper()
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.reqs) == 0 {
		t.Fatal("no request was recorded")
	}
	return c.reqs[len(c.reqs)-1]
}

func (c *capture) count() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.reqs)
}

// setup starts an httptest server that records every request and returns a
// Client pointed at its /v1 base URL. No test ever touches the LAN.
func setup(t *testing.T, h http.HandlerFunc) (*Client, *capture) {
	t.Helper()
	return setupWithBase(t, h, "/v1")
}

func setupWithBase(t *testing.T, h http.HandlerFunc, base string) (*Client, *capture) {
	t.Helper()
	cap := &capture{}
	wrapped := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cap.add(r)
		h(w, r)
	})
	srv := httptest.NewServer(wrapped)
	t.Cleanup(srv.Close)
	cli := New(Config{
		BaseURL:   srv.URL + base,
		Model:     "hermes-agent",
		SessionID: "sess-1",
		APIKey:    testKey,
		Timeout:   5 * time.Second,
	})
	return cli, cap
}

// assertNoSecret fails if err contains the fake key or any canary value.
func assertNoSecret(t *testing.T, err error, canaries ...string) {
	t.Helper()
	if err == nil {
		t.Fatal("expected an error, got nil")
	}
	msg := err.Error()
	if strings.Contains(msg, testKey) {
		t.Errorf("error string leaks the API key: %q", msg)
	}
	for _, c := range canaries {
		if strings.Contains(msg, c) {
			t.Errorf("error string leaks canary %q: %q", c, msg)
		}
	}
}

func decodeBody(t *testing.T, body []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		t.Fatalf("request body is not valid JSON: %v (%q)", err, body)
	}
	return m
}

func TestChatRequestShapeAndResponse(t *testing.T) {
	resp := `{"id":"chatcmpl-1","object":"chat.completion","model":"hermes-agent",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"pong","reasoning_content":"internal thinking MUST be ignored"},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}`
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, resp)
	})

	got, err := cli.Chat(context.Background(), []Message{{Role: "user", Content: "ping"}})
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if got != "pong" {
		t.Errorf("Chat content = %q, want %q", got, "pong")
	}

	req := cap.last(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %s, want POST", req.method)
	}
	if req.path != "/v1/chat/completions" {
		t.Errorf("path = %s, want /v1/chat/completions", req.path)
	}
	if req.auth != "Bearer "+testKey {
		t.Errorf("Authorization = %q, want Bearer header", req.auth)
	}
	if req.contentType != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", req.contentType)
	}
	body := decodeBody(t, req.body)
	if body["model"] != "hermes-agent" {
		t.Errorf("model = %v, want hermes-agent", body["model"])
	}
	if body["stream"] != false {
		t.Errorf("stream = %v, want false", body["stream"])
	}
	msgs, ok := body["messages"].([]any)
	if !ok || len(msgs) != 1 {
		t.Fatalf("messages = %v, want one element", body["messages"])
	}
	m0, _ := msgs[0].(map[string]any)
	if m0["role"] != "user" || m0["content"] != "ping" {
		t.Errorf("messages[0] = %v, want {role:user content:ping}", m0)
	}
	if cap.count() != 1 {
		t.Errorf("Chat issued %d requests, want exactly 1", cap.count())
	}
}

func TestChatEmptyChoicesReturnsEmptyString(t *testing.T) {
	cli, _ := setup(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"choices":[]}`)
	})
	got, err := cli.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
	if err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if got != "" {
		t.Errorf("Chat content = %q, want empty string", got)
	}
}

func TestChatServerErrorSingleAttemptNoSecret(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "CANARY-BODY boom", http.StatusInternalServerError)
	})
	_, err := cli.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
	assertNoSecret(t, err, "CANARY-BODY")
	if cap.count() != 1 {
		t.Errorf("Chat issued %d requests on 500, want exactly 1 (never retried)", cap.count())
	}
}

func TestStartRunReturnsRunIDOn202(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusAccepted)
		io.WriteString(w, `{"run_id":"run_42","status":"started"}`)
	})

	runID, err := cli.StartRun(context.Background(), "what is on my calendar tomorrow?")
	if err != nil {
		t.Fatalf("StartRun: %v", err)
	}
	if runID != "run_42" {
		t.Errorf("run_id = %q, want run_42", runID)
	}

	req := cap.last(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %s, want POST", req.method)
	}
	if req.path != "/v1/runs" {
		t.Errorf("path = %s, want /v1/runs", req.path)
	}
	if req.auth != "Bearer "+testKey {
		t.Errorf("Authorization = %q, want Bearer header", req.auth)
	}
	if req.contentType != "application/json" {
		t.Errorf("Content-Type = %q, want application/json", req.contentType)
	}
	body := decodeBody(t, req.body)
	if body["input"] != "what is on my calendar tomorrow?" {
		t.Errorf("input = %v, want the transcript", body["input"])
	}
	if body["session_id"] != "sess-1" {
		t.Errorf("session_id = %v, want sess-1", body["session_id"])
	}
	if cap.count() != 1 {
		t.Errorf("StartRun issued %d requests, want exactly 1 (never blind-retried)", cap.count())
	}
}

func TestStartRunQueuedStatusStillReturnsRunID(t *testing.T) {
	cli, _ := setup(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusAccepted)
		io.WriteString(w, `{"run_id":"run_q","status":"queued"}`)
	})
	runID, err := cli.StartRun(context.Background(), "hi")
	if err != nil {
		t.Fatalf("StartRun: %v", err)
	}
	if runID != "run_q" {
		t.Errorf("run_id = %q, want run_q", runID)
	}
}

func TestStartRunServerErrorNeverRetriedNoBodyNoSecret(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "CANARY-BODY exploded", http.StatusInternalServerError)
	})
	_, err := cli.StartRun(context.Background(), "hi")
	// Doc §7: run-creating errors are body-free; the request (which could
	// carry key material indirectly) is never echoed either.
	assertNoSecret(t, err, "CANARY-BODY")
	if cap.count() != 1 {
		t.Errorf("StartRun issued %d requests on 500, want exactly 1 (never blind-retried)", cap.count())
	}
	// The gateway processed the POST (it answered), so the failure marks the
	// run possibly-started — callers must not blind-retry (doc §6).
	if !errors.Is(err, ErrRunPossiblyStarted) {
		t.Errorf("err = %v, want it to wrap ErrRunPossiblyStarted", err)
	}
}

// A 409 on the run-creating POST is a DEFINITE rejection — the gateway
// answered and created no run for it — mapped to ErrRunConflict, never
// ErrRunPossiblyStarted: callers may act on the rejection (the streamer's
// cumulative path answers it with exactly one replacement run carrying the
// same input). Never blind-retried either way.
func TestStartRunConflictMapsToErrRunConflict(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "CANARY-BODY run_active", http.StatusConflict)
	})
	_, err := cli.StartRun(context.Background(), "hi")
	if err == nil {
		t.Fatal("expected an error on 409")
	}
	if !errors.Is(err, ErrRunConflict) {
		t.Errorf("err = %v, want it to wrap ErrRunConflict", err)
	}
	if errors.Is(err, ErrRunPossiblyStarted) {
		t.Errorf("err = %v, must NOT wrap ErrRunPossiblyStarted (the run demonstrably was not created)", err)
	}
	assertNoSecret(t, err, "CANARY-BODY")
	if cap.count() != 1 {
		t.Errorf("StartRun issued %d requests on 409, want exactly 1 (never blind-retried)", cap.count())
	}
}

// A transport-level StartRun failure (connection refused — the request
// never reached the gateway) is NOT marked possibly-started: callers may
// treat the words as undelivered and try again later.
func TestStartRunTransportErrorNotPossiblyStarted(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // make the request fail at the transport level
	cli, _ := setup(t, func(w http.ResponseWriter, r *http.Request) {
		t.Error("the cancelled request must never reach the server")
	})
	_, err := cli.StartRun(ctx, "hi")
	if err == nil {
		t.Fatal("StartRun: expected transport failure")
	}
	if errors.Is(err, ErrRunPossiblyStarted) {
		t.Errorf("err = %v, must NOT wrap ErrRunPossiblyStarted (the gateway never saw the POST)", err)
	}
}

func TestSteerAccepted(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"accepted":true}`)
	})
	ok, err := cli.Steer(context.Background(), "run_9", "[voice update] make it Helsinki")
	if err != nil {
		t.Fatalf("Steer: %v", err)
	}
	if !ok {
		t.Error("Steer accepted = false, want true")
	}
	req := cap.last(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %s, want POST", req.method)
	}
	if req.path != "/v1/runs/run_9/steer" {
		t.Errorf("path = %s, want /v1/runs/run_9/steer", req.path)
	}
	if req.auth != "Bearer "+testKey {
		t.Errorf("Authorization = %q, want Bearer header", req.auth)
	}
	body := decodeBody(t, req.body)
	if body["text"] != "[voice update] make it Helsinki" {
		t.Errorf("body = %v, want a text field", body)
	}
}

func TestSteerConflictMapsToErrNotAccepting(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"code":"run_not_accepting_steer"}`, http.StatusConflict)
	})
	ok, err := cli.Steer(context.Background(), "run_9", "late steer CANARY-BODY")
	if err == nil {
		t.Fatal("expected an error on 409")
	}
	if ok {
		t.Error("Steer accepted = true, want false on 409")
	}
	if !errors.Is(err, ErrNotAccepting) {
		t.Errorf("err = %v, want errors.Is ErrNotAccepting", err)
	}
	assertNoSecret(t, err, "CANARY-BODY")
	if cap.count() != 1 {
		t.Errorf("Steer issued %d requests on 409, want exactly 1", cap.count())
	}
}

func TestSteerOtherError(t *testing.T) {
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "CANARY-BODY nope", http.StatusInternalServerError)
	})
	ok, err := cli.Steer(context.Background(), "run_9", "text")
	if ok {
		t.Error("Steer accepted = true, want false on 500")
	}
	assertNoSecret(t, err, "CANARY-BODY")
	if cap.count() != 1 {
		t.Errorf("Steer issued %d requests, want exactly 1", cap.count())
	}
}

func TestStop(t *testing.T) {
	status := http.StatusOK
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/runs/run_9/stop" {
			if status != http.StatusOK {
				http.Error(w, "stop failed", status)
				return
			}
			w.WriteHeader(status)
			return
		}
		http.NotFound(w, r)
	})

	if err := cli.Stop(context.Background(), "run_9"); err != nil {
		t.Fatalf("Stop: %v", err)
	}
	req := cap.last(t)
	if req.method != http.MethodPost {
		t.Errorf("method = %s, want POST", req.method)
	}
	if req.path != "/v1/runs/run_9/stop" {
		t.Errorf("path = %s, want /v1/runs/run_9/stop", req.path)
	}
	if req.auth != "Bearer "+testKey {
		t.Errorf("Authorization = %q, want Bearer header", req.auth)
	}

	status = http.StatusInternalServerError
	if err := cli.Stop(context.Background(), "run_9"); err == nil {
		t.Error("expected an error on 500")
	}
}

func TestGetRunDecodesTerminalPayload(t *testing.T) {
	payload := `{"run_id":"run_9","status":"completed","output":"all done","error":"",` +
		`"session_id":"sess-1","pending_steer":"late steer text","partial":true}`
	cli, cap := setup(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, payload)
	})

	st, err := cli.GetRun(context.Background(), "run_9")
	if err != nil {
		t.Fatalf("GetRun: %v", err)
	}
	want := RunStatus{
		Status:       "completed",
		Output:       "all done",
		Error:        "",
		SessionID:    "sess-1",
		PendingSteer: "late steer text",
		Partial:      true,
	}
	if st != want {
		t.Errorf("GetRun = %+v, want %+v", st, want)
	}
	req := cap.last(t)
	if req.method != http.MethodGet {
		t.Errorf("method = %s, want GET", req.method)
	}
	if req.path != "/v1/runs/run_9" {
		t.Errorf("path = %s, want /v1/runs/run_9", req.path)
	}
	if req.auth != "Bearer "+testKey {
		t.Errorf("Authorization = %q, want Bearer header", req.auth)
	}
}

func TestGetRunError(t *testing.T) {
	cli, _ := setup(t, func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "CANARY-BODY", http.StatusNotFound)
	})
	_, err := cli.GetRun(context.Background(), "missing")
	assertNoSecret(t, err, "CANARY-BODY")
}

func TestContextDeadlinePropagates(t *testing.T) {
	cli, _ := setup(t, func(w http.ResponseWriter, r *http.Request) {
		// Block until the client gives up; the server context cancels then.
		<-r.Context().Done()
	})
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := cli.Chat(ctx, []Message{{Role: "user", Content: "hi"}})
	if err == nil {
		t.Fatal("expected an error when the context deadline fires")
	}
	assertNoSecret(t, err)
}

func TestClientTimeoutPropagates(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-release:
		case <-r.Context().Done():
		case <-time.After(10 * time.Second):
		}
	}))
	t.Cleanup(srv.Close)
	// Registered after srv.Close so it runs first (LIFO): unblocks the
	// handler before the server waits for in-flight requests.
	t.Cleanup(func() { close(release) })
	cli := New(Config{
		BaseURL: srv.URL + "/v1",
		APIKey:  testKey,
		Timeout: 50 * time.Millisecond,
	})
	_, err := cli.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}})
	if err == nil {
		t.Fatal("expected an error when the client timeout fires")
	}
	assertNoSecret(t, err)
}

func TestTransportErrorNeverRetriedNoSecret(t *testing.T) {
	var calls int
	var mu sync.Mutex
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		mu.Unlock()
		select {
		case <-release:
		case <-r.Context().Done():
		case <-time.After(10 * time.Second):
		}
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(release) })
	cli := New(Config{
		BaseURL: srv.URL + "/v1",
		Model:   "hermes-agent",
		APIKey:  testKey,
		Timeout: 50 * time.Millisecond,
	})
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := cli.StartRun(ctx, "hi")
	if err == nil {
		t.Fatal("expected an error on transport failure")
	}
	assertNoSecret(t, err)
	mu.Lock()
	n := calls
	mu.Unlock()
	if n != 1 {
		t.Errorf("server saw %d attempts, want exactly 1 (never blind-retried)", n)
	}
}

func TestBaseURLTrailingSlashTrimmed(t *testing.T) {
	cli, cap := setupWithBase(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, `{"choices":[{"message":{"content":"ok"}}]}`)
	}, "/v1/")
	if _, err := cli.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}}); err != nil {
		t.Fatalf("Chat: %v", err)
	}
	if p := cap.last(t).path; p != "/v1/chat/completions" {
		t.Errorf("path = %s, want /v1/chat/completions (trailing slash must be trimmed)", p)
	}
}

func TestStatusErrorUnrecoverable(t *testing.T) {
	cases := []struct {
		status int
		want   bool
	}{
		{http.StatusBadRequest, true},
		{http.StatusUnauthorized, true},
		{http.StatusNotFound, true},
		{http.StatusConflict, true},
		{http.StatusRequestTimeout, false},  // 408: retryable
		{http.StatusTooManyRequests, false}, // 429: retryable
		{http.StatusInternalServerError, false},
		{http.StatusServiceUnavailable, false},
	}
	for _, c := range cases {
		e := &StatusError{Operation: "get run", Status: c.status}
		if got := e.Unrecoverable(); got != c.want {
			t.Errorf("Unrecoverable() for status %d = %v, want %v", c.status, got, c.want)
		}
	}
}
