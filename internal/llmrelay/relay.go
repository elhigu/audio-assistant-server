// Package llmrelay is the LLM chat relay — an HTTP handler that proxies chat
// requests to a local OpenAI-compatible server (LM Studio at
// http://127.0.0.1:1234/v1, 3 slots) and streams the response back.
//
// The Python oracle has NO LLM relay service; this endpoint is a Go-rewrite
// addition (pinned by task-11-brief, mounted at POST /api/llm/chat by the
// Task 13 router). Request/response shapes follow the OpenAI
// chat-completions convention the brief pins:
//
//	POST /api/llm/chat
//	{"text": string (required), "system"?: string,
//	 "history"?: [{"role": string, "content": string}], "stream"?: bool}
//
// The relay builds an upstream messages array as [system?] + history +
// [user text] and POSTs {"model": cfg.Model (omitted when empty),
// "messages": [...], "stream": bool} to {BaseURL}/chat/completions.
//
// Behavior pinned by the brief:
//   - cfg.Enabled == false  → 503 {"error": "llm relay disabled"}
//   - invalid JSON          → 400 {"error": "invalid JSON body"}
//   - missing/empty text    → 400 {"error": "text is required"}
//   - upstream non-2xx      → 502 {"error": "llm upstream error: <status>"}
//   - upstream transport    → 502 {"error": "llm upstream error: <err>"}
//   - stream (default true) → byte-for-byte SSE passthrough, upstream status
//     and Content-Type passed through, one http.Flusher.Flush() per read so
//     chunks reach the client as they arrive.
//   - stream false          → status + body passthrough.
//
// Network hygiene: EXACTLY ONE upstream attempt per request — no retries —
// and the attempt is bounded by UpstreamTimeout (120s) via the request
// context. The upstream context is derived from the downstream request
// context, so a client disconnect cancels the upstream call too. Tests use
// httptest only; the LAN LM Studio is never contacted.
package llmrelay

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

	"audioserver/internal/config"
)

// UpstreamTimeout bounds the single upstream attempt (connect, headers and
// full body streaming). The Handler signature injects the *http.Client, so
// the handler enforces the bound itself through a per-request context.
const UpstreamTimeout = 120 * time.Second

// maxRelayBodyBytes caps the /api/llm/chat request body (final-review M3):
// the payload is a chat prompt (text + optional short history) as JSON —
// 1 MiB is generous for any legitimate chat request while preventing an
// oversized body from driving unbounded decoding. A package var so tests
// shrink it to exercise the 413 path instantly.
var maxRelayBodyBytes int64 = 1 << 20

// maxPassthroughChunk is the read buffer for streaming passthrough: one
// Write + Flush per read keeps SSE chunks flowing as they arrive.
const maxPassthroughChunk = 32 * 1024

// message is one entry of the OpenAI-style messages array.
type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// chatRequest is the relay's inbound JSON body. Stream is a pointer so an
// absent "stream" key (default true) is distinguishable from an explicit
// false.
type chatRequest struct {
	Text    string    `json:"text"`
	System  string    `json:"system,omitempty"`
	History []message `json:"history,omitempty"`
	Stream  *bool     `json:"stream,omitempty"`
}

// upstreamRequest is the JSON body sent to {BaseURL}/chat/completions.
// Model carries omitempty so an empty cfg.Model omits the key entirely.
type upstreamRequest struct {
	Model    string    `json:"model,omitempty"`
	Messages []message `json:"messages"`
	Stream   bool      `json:"stream"`
}

// Handler returns the POST /api/llm/chat handler. client performs the single
// upstream attempt; a nil client falls back to http.DefaultClient. The
// 120s upstream timeout is enforced per request via context regardless of the
// client's own Timeout.
func Handler(cfg config.LLMConfig, client *http.Client) http.HandlerFunc {
	if client == nil {
		client = http.DefaultClient
	}
	return func(w http.ResponseWriter, r *http.Request) {
		if !cfg.Enabled {
			writeJSONError(w, http.StatusServiceUnavailable, "llm relay disabled")
			return
		}

		// Size cap first (final-review M3): a cap breach is reported as 413,
		// never as the generic invalid-JSON 400 below.
		r.Body = http.MaxBytesReader(w, r.Body, maxRelayBodyBytes)
		var req chatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large")
				return
			}
			writeJSONError(w, http.StatusBadRequest, "invalid JSON body")
			return
		}
		if req.Text == "" {
			writeJSONError(w, http.StatusBadRequest, "text is required")
			return
		}

		stream := true
		if req.Stream != nil {
			stream = *req.Stream
		}

		// messages = [system?] + history + [user text]
		messages := make([]message, 0, len(req.History)+2)
		if req.System != "" {
			messages = append(messages, message{Role: "system", Content: req.System})
		}
		messages = append(messages, req.History...)
		messages = append(messages, message{Role: "user", Content: req.Text})

		body, err := encodeUpstreamRequest(cfg, messages, stream)
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "llm request encode failed")
			return
		}

		// The upstream attempt is bounded by UpstreamTimeout via a context
		// derived from the downstream request context (so a client
		// disconnect cancels it too). The cancel stays deferred until the
		// handler returns: the response body is tied to ctx and must remain
		// readable while it is relayed.
		ctx, cancel := context.WithTimeout(r.Context(), UpstreamTimeout)
		defer cancel()

		// Exactly one attempt — no retries.
		resp, err := postUpstream(ctx, client, cfg, body)
		if err != nil {
			writeJSONError(w, http.StatusBadGateway, "llm upstream error: "+err.Error())
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode < 200 || resp.StatusCode > 299 {
			writeJSONError(w, http.StatusBadGateway,
				fmt.Sprintf("llm upstream error: %d", resp.StatusCode))
			return
		}

		// 2xx: status + Content-Type passthrough.
		if ct := resp.Header.Get("Content-Type"); ct != "" {
			w.Header().Set("Content-Type", ct)
		}
		w.WriteHeader(resp.StatusCode)

		if stream {
			relayStream(w, resp.Body)
			return
		}
		_, _ = io.Copy(w, resp.Body)
	}
}

// encodeUpstreamRequest marshals the pinned upstream wire shape — {"model"
// (omitted when cfg.Model is empty), "messages", "stream"} — sent to
// {BaseURL}/chat/completions. Shared by the HTTP handler and the auto-send
// worker so the two cannot drift.
func encodeUpstreamRequest(cfg config.LLMConfig, messages []message, stream bool) ([]byte, error) {
	return json.Marshal(upstreamRequest{
		Model:    cfg.Model,
		Messages: messages,
		Stream:   stream,
	})
}

// postUpstream performs the SINGLE-ATTEMPT POST of an encoded upstream
// request body to {BaseURL}/chat/completions — no retries. ctx must already
// be bounded by UpstreamTimeout (both callers derive it themselves: the
// handler from the downstream request context, the auto-send worker from
// its stop context) because the returned response body stays tied to ctx and
// must remain usable for as long as the caller reads it — postUpstream
// therefore does NOT cancel it. The caller owns and closes the body.
func postUpstream(ctx context.Context, client *http.Client, cfg config.LLMConfig, body []byte) (*http.Response, error) {
	upstreamURL := strings.TrimRight(cfg.BaseURL, "/") + "/chat/completions"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, upstreamURL, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	return client.Do(req)
}

// relayStream copies the upstream body to the client byte-for-byte, flushing
// after every successful read so each SSE chunk is delivered as it arrives.
// A write or read error ends the relay (the upstream body close happens in
// the caller's defer).
func relayStream(w http.ResponseWriter, body io.Reader) {
	flusher, _ := w.(http.Flusher) // httptest/server ResponseWriters implement it
	buf := make([]byte, maxPassthroughChunk)
	for {
		n, err := body.Read(buf)
		if n > 0 {
			if _, werr := w.Write(buf[:n]); werr != nil {
				return
			}
			if flusher != nil {
				flusher.Flush()
			}
		}
		if err != nil {
			return // io.EOF (or upstream error) ends the stream
		}
	}
}

// writeJSONError writes the rewrite's simplified error body: {"error": msg}
// (marshal + write, no encoder trailing newline — same shape as
// internal/stt/mockserver's JSON responses).
func writeJSONError(w http.ResponseWriter, status int, msg string) {
	body, _ := json.Marshal(map[string]string{"error": msg})
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
