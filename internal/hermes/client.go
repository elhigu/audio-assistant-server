package hermes

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ErrNotAccepting is returned (wrapped) by Steer when the gateway answers
// 409 run_not_accepting_steer: the run is no longer running, so the caller
// must start a new run with the same session_id (API doc §6).
var ErrNotAccepting = errors.New("hermes: run not accepting steer")

// ErrRunPossiblyStarted marks a StartRun failure where the gateway
// demonstrably processed the run-creating POST — a non-2xx status, an
// undecodable response body, or an empty run_id — so the run may exist even
// though the call failed. Callers must treat the run as possibly-started and
// never blind-retry the run-creating POST (doc §6): a retry could start the
// agent twice. Transport-level failures (errors from the request itself) are
// NOT wrapped — callers classify those themselves (a deadline/cancellation
// means the response was lost after the request left; a connection-level
// refusal means it never reached the gateway).
var ErrRunPossiblyStarted = errors.New("hermes: run possibly started")

// ErrRunConflict is returned (wrapped) by StartRun when the gateway answers
// 409 on the run-creating POST: a DEFINITE rejection — the gateway responded
// and created no run for this POST (unlike ErrRunPossiblyStarted, where the
// response may have been lost after the request left). The conflict is
// against the client's single active run slot (doc §5): some other run of
// this session is still active. Callers may act on the rejection (e.g. the
// streamer's cumulative path answers it with exactly one replacement run
// carrying the same input); it is never itself a blind retry.
var ErrRunConflict = errors.New("hermes: run conflict")

// Config configures a Client. Timeout is per-request; callers clamp it to
// >= 300 s for runs (API doc §2 — the agent may run tools for minutes).
type Config struct {
	BaseURL   string        // e.g. http://host:8642/v1
	Model     string        //
	SessionID string        // stable client id; reusing it keeps context across runs
	APIKey    string        // Bearer token; never logged or echoed in errors
	Timeout   time.Duration // per-request http.Client timeout
}

// Message is one chat-completions message (Path A).
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// RunStatus is the decoded run-status payload (API doc §4.4). Partial marks
// degraded results; PendingSteer carries a steer that landed right as the
// run finished — replay it into the next run (doc §4.2).
type RunStatus struct {
	Status       string `json:"status"` // queued | running | completed | failed | cancelled
	Output       string `json:"output"` // final text when terminal
	Error        string `json:"error"`  // when failed
	SessionID    string `json:"session_id"`
	PendingSteer string `json:"pending_steer"`
	Partial      bool   `json:"partial"`
}

// Client talks to the Hermes gateway over both API paths. It performs
// exactly one HTTP attempt per call — there is no retry logic anywhere
// (API doc §6: never blind-retry a run-creating POST).
type Client struct {
	cfg  Config
	http *http.Client
}

// New builds a Client for cfg.
func New(cfg Config) *Client {
	return &Client{cfg: cfg, http: &http.Client{Timeout: cfg.Timeout}}
}

// Chat performs Path A: a stateless chat completion (POST /chat/completions,
// stream:false, single attempt). It returns choices[0].message.content, or
// "" when choices is empty. Any reasoning_content field is ignored (unknown
// JSON fields are dropped by encoding/json).
func (c *Client) Chat(ctx context.Context, messages []Message) (string, error) {
	body := struct {
		Model    string    `json:"model"`
		Messages []Message `json:"messages"`
		Stream   bool      `json:"stream"`
	}{Model: c.cfg.Model, Messages: messages, Stream: false}

	resp, err := c.do(ctx, http.MethodPost, "/chat/completions", body)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp, "chat"); err != nil {
		return "", err
	}

	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", fmt.Errorf("hermes: chat decode response: %w", err)
	}
	if len(out.Choices) == 0 {
		return "", nil
	}
	return out.Choices[0].Message.Content, nil
}

// StartRun creates a run (POST /runs with input + session_id). It expects
// 202 and returns the run_id. This is the run-creating call: exactly one
// attempt per call, never blind-retried (API doc §6), and its error strings
// are body-free (doc §7). A 409 answer maps to ErrRunConflict (the gateway
// responded and created no run — a definite rejection); other post-connect
// failures map to ErrRunPossiblyStarted-wrapped errors.
func (c *Client) StartRun(ctx context.Context, input string) (string, error) {
	body := struct {
		Input     string `json:"input"`
		SessionID string `json:"session_id"`
	}{Input: input, SessionID: c.cfg.SessionID}

	resp, err := c.do(ctx, http.MethodPost, "/runs", body)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	// A 409 is a DEFINITE rejection: the gateway answered the run-creating
	// POST and created no run for it (some other run of this session holds
	// the single active slot). It is NOT ErrRunPossiblyStarted — the run
	// demonstrably was not created — so callers may act on the rejection
	// (the streamer's cumulative path answers it with exactly one
	// replacement run carrying the same input).
	if resp.StatusCode == http.StatusConflict {
		return "", fmt.Errorf("hermes: start run: %w", ErrRunConflict)
	}
	// Every failure below happens AFTER the request reached the gateway and it
	// responded: the run may have been created. Mark all of them so callers
	// never blind-retry (doc §6).
	if err := checkStatus(resp, "start run"); err != nil {
		return "", fmt.Errorf("%w: %w", ErrRunPossiblyStarted, err)
	}

	var out struct {
		RunID string `json:"run_id"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", fmt.Errorf("%w: hermes: start run decode response: %w", ErrRunPossiblyStarted, err)
	}
	if out.RunID == "" {
		return "", fmt.Errorf("%w: hermes: start run: empty run_id in response", ErrRunPossiblyStarted)
	}
	return out.RunID, nil
}

// Steer injects text into a running run (POST /runs/{runID}/steer).
// 200 → (true, nil). 409 run_not_accepting_steer → (false, ErrNotAccepting):
// the caller starts a new run with the same session_id. Other non-2xx → error.
func (c *Client) Steer(ctx context.Context, runID, text string) (bool, error) {
	resp, err := c.do(ctx, http.MethodPost, "/runs/"+runID+"/steer", struct {
		Text string `json:"text"`
	}{Text: text})
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()

	switch {
	case resp.StatusCode == http.StatusOK:
		return true, nil
	case resp.StatusCode == http.StatusConflict:
		return false, fmt.Errorf("hermes: steer run %s: %w", runID, ErrNotAccepting)
	default:
		return false, fmt.Errorf("hermes: steer status %d", resp.StatusCode)
	}
}

// Stop cancels a run (POST /runs/{runID}/stop). Best-effort: an error is
// returned only for transport failures or non-2xx responses.
func (c *Client) Stop(ctx context.Context, runID string) error {
	resp, err := c.do(ctx, http.MethodPost, "/runs/"+runID+"/stop", nil)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return checkStatus(resp, "stop")
}

// GetRun polls run status (GET /runs/{runID}) and decodes the payload.
func (c *Client) GetRun(ctx context.Context, runID string) (RunStatus, error) {
	resp, err := c.do(ctx, http.MethodGet, "/runs/"+runID, nil)
	if err != nil {
		return RunStatus{}, err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp, "get run"); err != nil {
		return RunStatus{}, err
	}

	var st RunStatus
	if err := json.NewDecoder(resp.Body).Decode(&st); err != nil {
		return RunStatus{}, fmt.Errorf("hermes: get run decode response: %w", err)
	}
	return st, nil
}

// do issues one request to BaseURL+path with Bearer auth and a JSON
// content type. A nil body sends no request body. Error strings name only
// the method, path, and reason — never the key or any payload.
func (c *Client) do(ctx context.Context, method, path string, body any) (*http.Response, error) {
	var reader io.Reader
	if body != nil {
		data, err := json.Marshal(body)
		if err != nil {
			return nil, fmt.Errorf("hermes: encode request: %w", err)
		}
		reader = bytes.NewReader(data)
	}
	url := strings.TrimRight(c.cfg.BaseURL, "/") + path
	req, err := http.NewRequestWithContext(ctx, method, url, reader)
	if err != nil {
		return nil, fmt.Errorf("hermes: build %s request: %w", method, err)
	}
	req.Header.Set("Authorization", "Bearer "+c.cfg.APIKey)
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, fmt.Errorf("hermes: %s %s: %w", method, path, err)
	}
	return resp, nil
}

// checkStatus maps any non-2xx response to a body-free StatusError naming
// the operation and the status code.
func checkStatus(resp *http.Response, operation string) error {
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		return &StatusError{Operation: operation, Status: resp.StatusCode}
	}
	return nil
}

// StatusError is a non-2xx answer from the gateway. Error() keeps the
// body-free "hermes: <operation> status <code>" shape — never the payload.
type StatusError struct {
	Operation string
	Status    int
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("hermes: %s status %d", e.Operation, e.Status)
}

// Unrecoverable reports a 4xx answer: the gateway itself refused the
// request (a run id it no longer knows, a rejected credential), so
// retrying the identical request cannot change the answer. Transport
// failures and 5xx answers stay retryable — and so do 408 Request
// Timeout and 429 Too Many Requests: both are TRANSIENT (a rate-limited
// or timed-out poll of a run that already completed must still get its
// reply), never a refusal of the request itself.
func (e *StatusError) Unrecoverable() bool {
	switch e.Status {
	case http.StatusRequestTimeout, http.StatusTooManyRequests:
		return false
	}
	return e.Status >= 400 && e.Status < 500
}
