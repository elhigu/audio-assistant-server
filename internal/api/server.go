// Package api is the HTTP + WebSocket surface of the audio-detection
// server — the Go port of the Python oracle's adapters/api.py (FastAPI).
//
// Routes (all pinned by the Task 13 brief / contract extraction):
//
//	GET  /api/health          — status, started_at, components, stt_mode,
//	                            stt_service_available; status aggregation
//	                            error > degraded > ok, unreported components
//	                            default "ok".
//	GET  /api/devices         — the store's ingress state, six snake_case
//	                            fields, offset-free last_seen.
//	GET  /api/speakers        — the voice-id inventory; empty when no
//	                            service is wired.
//	POST /api/enroll          — base64 PCM16 enrollment with the oracle's
//	                            check order (503 → 422 → 400 → 409 → 500).
//	GET  /api/events/history  — newest-first event history, Python
//	                            negative-limit semantics, default limit 50.
//	WS   /ws/events           — detection events broadcast as
//	                            {"type":"event","data":<Event>}; text "ping"
//	                            → raw text "pong".
//	POST /api/llm/chat        — the pre-wired llmrelay handler, mounted
//	                            POST-only when Deps.LLM is non-nil.
//	GET  /api/telemetry       — the telemetry Snapshot (recent records
//	                            newest-first + per-mode aggregates),
//	                            mounted when Deps.Telemetry is non-nil.
//	POST /api/diagnostics/write — writes the session diagnostics bundle
//	                            (utterance audio WAVs, debug log, events,
//	                            state, telemetry, redacted config,
//	                            versions, manifest, README); 200
//	                            {"dir","files"} or 500 {"error"}; mounted
//	                            when Deps.Diagnostics is non-nil.
//
// Any other path gets the JSON 404 {"error": "not found"}. Every Event
// serializes through events.Event.MarshalJSON, so timestamps are the
// oracle's offset-free isoformat everywhere (health/devices render
// datetimes through events.FormatISO for the same reason).
package api

import (
	"net/http"

	"audioserver/internal/diagnostics"
	"audioserver/internal/events"
	"audioserver/internal/telemetry"
	"audioserver/internal/voiceid"
)

// Deps bundles everything the router serves. Nil pointers are the "not
// wired" states: VoiceID nil → /api/speakers empty and /api/enroll 503;
// STTAvailable nil → health reports stt_mode "local" and
// stt_service_available false; LLM nil → the /api/llm/chat route is absent
// (404).
type Deps struct {
	// Store backs /api/health, /api/devices and /api/events/history.
	Store *events.Store

	// Bus is the detection-event bus the /ws/events hub subscribes to.
	Bus *events.Bus

	// VoiceID is the speaker service behind /api/speakers and /api/enroll.
	VoiceID *voiceid.Service

	// STTMode is the configured STT mode reported by /api/health. It is
	// only consulted when STTAvailable is non-nil; an empty mode falls back
	// to "local" (oracle getattr default).
	STTMode string

	// STTAvailable probes STT service availability for /api/health. A nil
	// func is the "no STT service wired" state. When non-nil, health also
	// DERIVES components.stt at request time from the live result (via the
	// shared stt.ComponentStatus mapping) instead of the boot probe's
	// frozen store write — a post-boot outage degrades the payload instead
	// of contradicting stt_service_available.
	STTAvailable func() bool

	// LLM is the pre-wired LLM relay handler (llmrelay.Handler), mounted
	// POST-only at /api/llm/chat. Nil means the route is absent.
	LLM http.Handler

	// Telemetry snapshots the Hermes streaming telemetry recorder for
	// GET /api/telemetry (recent records newest-first + per-mode
	// aggregates). Nil means streaming is off and the route is absent —
	// the same nil discipline as LLM.
	Telemetry func() telemetry.Snapshot

	// Diagnostics writes the session diagnostics bundle for
	// POST /api/diagnostics/write. Nil means the route is absent (the
	// writer is always wired by server.Build, so this is the typed
	// "not wired" state for tests).
	Diagnostics func() (diagnostics.Result, error)
}

// NewRouter builds the stdlib ServeMux with every route of the brief.
func NewRouter(deps Deps) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/health", healthHandler(deps))
	mux.HandleFunc("GET /api/devices", devicesHandler(deps))
	mux.HandleFunc("GET /api/speakers", speakersHandler(deps))
	mux.HandleFunc("POST /api/enroll", enrollHandler(deps))
	mux.HandleFunc("GET /api/events/history", historyHandler(deps))
	if deps.LLM != nil {
		mux.Handle("POST /api/llm/chat", deps.LLM)
	}
	if deps.Telemetry != nil {
		mux.HandleFunc("GET /api/telemetry", telemetryHandler(deps))
	}
	if deps.Diagnostics != nil {
		mux.HandleFunc("POST /api/diagnostics/write", diagnosticsHandler(deps))
	}
	// The hub subscribes its single broadcast handler to the bus here (see
	// ws.go for why it cannot be per-connection).
	hub := newHub(deps.Bus)
	mux.HandleFunc("/ws/events", hub.serve)
	// Catch-all: unmatched paths (and method mismatches against registered
	// paths) get the JSON 404 instead of the stdlib plain-text one.
	mux.Handle("/", http.HandlerFunc(notFoundHandler))
	return mux
}

// notFoundHandler answers any unrouted request with the contract's JSON 404.
func notFoundHandler(w http.ResponseWriter, _ *http.Request) {
	writeJSONError(w, http.StatusNotFound, "not found")
}
