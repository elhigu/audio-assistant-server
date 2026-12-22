package api

// HTTP handlers for the read endpoints, enrollment, and history. All JSON
// responses go through writeJSON (marshal + write, no encoder trailing
// newline — the shape internal/llmrelay and internal/stt/mockserver use);
// Event payloads serialize through events.Event.MarshalJSON so timestamps
// keep the oracle's offset-free isoformat, and bare datetimes (health's
// started_at, devices' last_seen, speakers' created_at) render through
// events.FormatISO for the same reason.

import (
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"slices"
	"strconv"

	"audioserver/internal/events"
	"audioserver/internal/stt"
)

// maxEnrollBodyBytes caps the /api/enroll request body (final-review M3):
// enrollment samples are base64 PCM (4/3 raw overhead), so 32 MiB admits
// ~24 MB of raw audio — minutes of 16 kHz/16-bit mono across any number of
// multi-second clips, far beyond what enrollment needs — while preventing an
// oversized body from driving unbounded decoding. A package var so tests
// shrink it to exercise the 413 path instantly.
var maxEnrollBodyBytes int64 = 32 << 20

// healthComponents are the canonical component names /api/health reports;
// unreported ones default to "ok". The first three mirror the oracle
// (adapters/api.py::COMPONENTS); "vad" and "voiceid" are spec-mandated
// ADDITIONS, not oracle parity — the endpointing design's anti-goal
// forbids silent failure modes, so a broken/missing VAD or speaker
// embedder surfaces here (and in the logs) instead of leaving
// /api/health saying "ok" while nothing transcribes or identifies.
var healthComponents = []string{"udp", "wakeword", "stt", "vad", "voiceid"}

// defaultHistoryLimit is the oracle's history endpoint default (limit: int = 50).
const defaultHistoryLimit = 50

// ---------------------------------------------------------------- health

type healthResponse struct {
	Status              string            `json:"status"`
	StartedAt           string            `json:"started_at"`
	Components          map[string]string `json:"components"`
	STTMode             string            `json:"stt_mode"`
	STTServiceAvailable bool              `json:"stt_service_available"`
}

func healthHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		reported := deps.Store.ComponentStatus()

		// STT nil-defaults follow the pointer-nil shape: a nil
		// STTAvailable is the "no service wired" state → mode "local",
		// available false.
		mode, available := "local", false
		if deps.STTAvailable != nil {
			available = deps.STTAvailable()
			mode = deps.STTMode
			if mode == "" {
				mode = "local"
			}
		}

		components := make(map[string]string, len(healthComponents))
		for _, name := range healthComponents {
			if value, ok := reported[name]; ok {
				components[name] = value
			} else {
				components[name] = "ok"
			}
		}
		// With the seam wired, components["stt"] is DERIVED AT REQUEST TIME
		// from the live availability instead of the boot probe's frozen
		// store write (spec: "probe per utterance; unreachable → status
		// degraded" — a post-boot outage must not leave the payload
		// self-contradictory, components.stt "ok" beside
		// stt_service_available false). The mapping is stt.ComponentStatus,
		// the single source shared with the server's boot probe, and the
		// store keeps its role for every other component. A nil seam (no
		// STT wired) keeps the store's value untouched.
		//
		// Known limitation: with wyoming streaming as the primary path a
		// successful stream never probes the HTTP service, so the derived
		// status reflects the FALLBACK service's last probe; wyoming session
		// breakage surfaces via its WARN logs instead.
		if deps.STTAvailable != nil {
			components["stt"] = stt.ComponentStatus(available, mode)
		}

		// Aggregation: any "error" → "error", else any "degraded" →
		// "degraded", else "ok".
		status := "ok"
		hasError, hasDegraded := false, false
		for _, value := range components {
			switch value {
			case "error":
				hasError = true
			case "degraded":
				hasDegraded = true
			}
		}
		if hasError {
			status = "error"
		} else if hasDegraded {
			status = "degraded"
		}

		writeJSON(w, http.StatusOK, healthResponse{
			Status:              status,
			StartedAt:           events.FormatISO(deps.Store.StartedAt),
			Components:          components,
			STTMode:             mode,
			STTServiceAvailable: available,
		})
	}
}

// ---------------------------------------------------------------- devices

// deviceResponse is the wire form of events.DeviceStatus, which carries no
// json tags of its own; last_seen renders through FormatISO (offset-free,
// oracle parity).
type deviceResponse struct {
	DeviceID           string   `json:"device_id"`
	SourceKind         string   `json:"source_kind"`
	LastSeen           string   `json:"last_seen"`
	AudioLevelDBFS     *float64 `json:"audio_level_dbfs"`
	IngressOK          bool     `json:"ingress_ok"`
	BufferDepthPackets int      `json:"buffer_depth_packets"`
}

func devicesHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		devices := deps.Store.Devices()
		out := make([]deviceResponse, 0, len(devices))
		for _, d := range devices {
			out = append(out, deviceResponse{
				DeviceID:           d.DeviceID,
				SourceKind:         d.SourceKind,
				LastSeen:           events.FormatISO(d.LastSeen),
				AudioLevelDBFS:     d.AudioLevelDBFS,
				IngressOK:          d.IngressOK,
				BufferDepthPackets: d.BufferDepthPackets,
			})
		}
		writeJSON(w, http.StatusOK, map[string]any{"devices": out})
	}
}

// ---------------------------------------------------------------- speakers

// speakerResponse is the wire form of voiceid.SpeakerInfo. CreatedAt is
// rendered through events.FormatISO rather than the raw time.Time marshal
// (RFC3339 WITH offset), matching the oracle's list_speakers() isoformat
// strings and the global no-offset constraint.
type speakerResponse struct {
	SpeakerID   string  `json:"speaker_id"`
	Name        *string `json:"name"`
	SampleCount int     `json:"sample_count"`
	CreatedAt   string  `json:"created_at"`
}

func speakersHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		out := []speakerResponse{} // never null, wired or not
		if deps.VoiceID != nil {
			for _, info := range deps.VoiceID.List() {
				out = append(out, speakerResponse{
					SpeakerID:   info.ID,
					Name:        info.Name,
					SampleCount: info.SampleCount,
					CreatedAt:   events.FormatISO(info.CreatedAt),
				})
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{"speakers": out})
	}
}

// ---------------------------------------------------------------- enroll

// enrollRequest is the oracle's EnrollRequest: speaker_id required, name
// optional, samples base64 PCM16 (absent or empty → enroll without audio).
type enrollRequest struct {
	SpeakerID string   `json:"speaker_id"`
	Name      *string  `json:"name"`
	Samples   []string `json:"samples"`
}

type enrollSuccess struct {
	Success     bool   `json:"success"`
	SpeakerID   string `json:"speaker_id"`
	SampleCount int    `json:"sample_count"`
}

func enrollHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		// Check order pinned by the brief: 503 → body decode → speaker_id →
		// base64 → empty-sample → duplicate → enroll+samples.
		if deps.VoiceID == nil {
			writeJSONError(w, http.StatusServiceUnavailable, "speaker enrollment unavailable")
			return
		}
		// Size cap first (final-review M3): a cap breach is reported as 413,
		// never as the generic invalid-JSON envelope below.
		r.Body = http.MaxBytesReader(w, r.Body, maxEnrollBodyBytes)
		var req enrollRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			var maxErr *http.MaxBytesError
			if errors.As(err, &maxErr) {
				writeJSONError(w, http.StatusRequestEntityTooLarge, "request body too large")
				return
			}
			// Approved deviation: the oracle's 422 comes from pydantic's
			// validation detail; the rewrite uses the simplified error body.
			writeJSONError(w, http.StatusUnprocessableEntity, "invalid JSON body")
			return
		}
		if req.SpeakerID == "" {
			writeJSONError(w, http.StatusUnprocessableEntity, "speaker_id is required")
			return
		}

		// Strict standard-base64 decode (padding validated) of every sample
		// BEFORE any profile is created.
		samples := make([][]byte, 0, len(req.Samples))
		for _, sample := range req.Samples {
			pcm, err := base64.StdEncoding.DecodeString(sample)
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "sample is not valid base64")
				return
			}
			samples = append(samples, pcm)
		}
		// Reject empty audio BEFORE creating the profile: an un-embeddable
		// zero-sample profile is permanently stuck (future enrolls 409,
		// identification skips it).
		if slices.ContainsFunc(samples, func(pcm []byte) bool { return len(pcm) == 0 }) {
			writeJSONError(w, http.StatusBadRequest, "sample decodes to empty audio")
			return
		}

		if !deps.VoiceID.Enroll(req.SpeakerID, req.Name) {
			// Oracle parity: Python repr() quoting — single quotes.
			writeJSONError(w, http.StatusConflict,
				fmt.Sprintf("speaker '%s' already enrolled", req.SpeakerID))
			return
		}
		for _, pcm := range samples {
			ok, err := deps.VoiceID.AddSample(req.SpeakerID, pcm)
			if !ok || err != nil {
				// Mid-enrollment failure: roll the half-created profile back
				// so the client can retry.
				slog.Error("enrollment sample failed; rolling back",
					"speaker_id", req.SpeakerID, "error", err)
				deps.VoiceID.Remove(req.SpeakerID)
				writeJSONError(w, http.StatusInternalServerError,
					"enrollment failed; profile rolled back")
				return
			}
		}
		writeJSON(w, http.StatusOK, enrollSuccess{
			Success:     true,
			SpeakerID:   req.SpeakerID,
			SampleCount: len(samples),
		})
	}
}

// ---------------------------------------------------------------- history

func historyHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		limit := defaultHistoryLimit
		if q := r.URL.Query().Get("limit"); q != "" {
			n, err := strconv.Atoi(q)
			if err != nil {
				writeJSONError(w, http.StatusUnprocessableEntity, "limit must be an integer")
				return
			}
			limit = n
		}
		// Store.RecentEventsNewestFirst owns the Python negative-limit
		// semantics (limit 0 → all newest-first; negative drops the oldest).
		writeJSON(w, http.StatusOK, map[string]any{"events": deps.Store.RecentEventsNewestFirst(limit)})
	}
}

// ---------------------------------------------------------------- telemetry

// telemetryHandler serves GET /api/telemetry: the telemetry.Snapshot as-is
// (records newest-first + per-mode aggregates, Task 4's struct tags are the
// wire contract). The route is only mounted when Deps.Telemetry is non-nil
// (streaming off → route absent, JSON 404 like every unrouted path), so
// the seam is never nil here. Read-only, no auth — matching the other
// LAN-bound read endpoints.
func telemetryHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		writeJSON(w, http.StatusOK, deps.Telemetry())
	}
}

// ---------------------------------------------------------------- diagnostics

// diagnosticsHandler writes the session diagnostics bundle on demand (the
// HTTP twin of the TUI 'd' key; the server wires ONE serialized writer
// for both). 200 carries {"dir","files"} — the absolute bundle directory
// and the file names inside it; a write failure is a 500 with a
// body-free error string (the writer's own errors never echo bundle
// contents). No auth — matching every existing LAN endpoint.
func diagnosticsHandler(deps Deps) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) {
		res, err := deps.Diagnostics()
		if err != nil {
			writeJSONError(w, http.StatusInternalServerError, "diagnostics write failed: "+err.Error())
			return
		}
		writeJSON(w, http.StatusOK, res)
	}
}

// ---------------------------------------------------------------- JSON

// writeJSON marshals v and writes it as the response body: marshal + write,
// no encoder trailing newline (the shape internal/llmrelay and
// internal/stt/mockserver use).
func writeJSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		// Unreachable for the fixed response shapes above; fail safe.
		http.Error(w, "internal error", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

// writeJSONError writes the rewrite's simplified error body: {"error": msg}.
func writeJSONError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}
