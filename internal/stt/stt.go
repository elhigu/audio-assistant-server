// Package stt is the speech-to-text HTTP client for the audio server — a port
// of the Python oracle src/audio_server/services/whisper_service.py.
//
// It speaks the Whisper-compatible wire protocol: probe with GET {base}/health,
// transcribe with a multipart POST to {base}/v1/audio/transcriptions (a single
// WAV file part), and normalize the returned "text". Three service modes are
// supported:
//
//   - service_strict:        probe first; unreachable → error (fail fast).
//   - service_with_fallback: probe; unreachable OR request failure → the
//     FallbackTranscript label with a nil error (never fails the pipeline).
//   - mock:                  the same HTTP client path as the real service,
//     pointed at a MockSTTServer (internal/stt/mockserver); fails fast like
//     strict when nothing listens.
//
// The Python oracle's "local" mode (an in-process faster-whisper engine) is a
// deliberate deviation here: the Go rewrite ships NO in-process fallback engine
// (global-constraints deviation #3), so "local" is accepted only as a
// code-level alias that New resolves to service_with_fallback with a warning.
// This is the ONLY place the alias resolves — the config layer (internal/config)
// validates membership and leaves "local" intact.
//
// Network hygiene: exactly one upstream attempt per Transcribe — no retries.
package stt

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strings"
	"sync"
	"time"
)

// STT modes. ModeLocal is the Python oracle's legacy code default; here it is
// a code-level alias that New resolves to ModeFallback (with a warning).
const (
	ModeLocal    = "local"
	ModeStrict   = "service_strict"
	ModeFallback = "service_with_fallback"
	ModeMock     = "mock"
)

// ResolveMode maps a configured mode to its effective one: the legacy
// ModeLocal alias resolves to ModeFallback; every other mode passes through
// unchanged (unknown modes are New's to reject). This is the SINGLE source
// of the alias mapping: New uses it for the service's effective mode, and
// the server's wyoming wiring gate uses it so the gate can never diverge
// from what actually transcribes.
func ResolveMode(mode string) string {
	if mode == ModeLocal {
		return ModeFallback
	}
	return mode
}

// ComponentStatus maps a probe result to the /api/health "stt" component
// value: available → "ok"; unavailable with a fallback-capable mode (local
// transcription still works) → "degraded"; else → "error". The SINGLE
// source of that mapping, shared by the server's boot probe (Start) and
// the health handler's request-time derivation, so the two can never
// drift. The mode goes through ResolveMode, so the legacy "local" alias
// maps like its effective mode.
func ComponentStatus(available bool, mode string) string {
	if available {
		return "ok"
	}
	if ResolveMode(mode) == ModeFallback {
		return "degraded"
	}
	return "error"
}

// FallbackTranscript is the label returned (with a nil error) whenever a
// service-mode transcription is unavailable — unreachable service, request
// failure, or a response missing its "text" field. Mirrors the Python oracle's
// transcription.FALLBACK_TRANSCRIPT.
const FallbackTranscript = "[transcription unavailable]"

const (
	healthPath        = "/health"
	transcriptionPath = "/v1/audio/transcriptions"

	// The audio invariant: PCM16LE mono 16 kHz everywhere (global-constraints).
	defaultSampleRate = 16000
	defaultChannels   = 1
)

// localAliasWarning is logged (once, at construction) when mode == "local".
const localAliasWarning = "stt mode 'local' is not supported; using service_with_fallback"

// ServiceStatus is the result of the most recent probe / service interaction.
// It mirrors the Python oracle's services.whisper_service.ServiceStatus
// (last_check → LastCheck; error is a string, empty when the probe succeeded).
type ServiceStatus struct {
	Available bool
	Mode      string
	LastCheck time.Time
	Error     string
}

// Service is a mode-aware STT front over a Whisper-compatible HTTP service.
// It satisfies the orchestrator's (Task 12) Transcriber seam
// (Transcribe([]byte) (string, error)) structurally. Safe for concurrent use:
// the probe status is mutex-guarded and the HTTP client is concurrency-safe.
type Service struct {
	mode           string // resolved mode (ModeLocal already mapped to ModeFallback)
	baseURL        string
	probeTimeout   time.Duration
	requestTimeout time.Duration
	client         *http.Client
	logger         *slog.Logger

	mu     sync.Mutex
	status ServiceStatus
}

// New builds a Service for the given mode. It returns an error for an unknown
// mode; "local" is resolved to ModeFallback (via ResolveMode, the single
// source of the alias mapping) and logged with localAliasWarning.
// probeTimeout bounds the GET /health probe; requestTimeout bounds the
// transcription POST.
func New(mode string, baseURL string, probeTimeout, requestTimeout time.Duration) (*Service, error) {
	logger := slog.Default()
	resolved := mode
	switch mode {
	case ModeLocal:
		logger.Warn(localAliasWarning)
		resolved = ResolveMode(mode)
	case ModeStrict, ModeFallback, ModeMock:
		// Known service modes; nothing to resolve.
	default:
		return nil, fmt.Errorf("stt: unknown mode %q; expected one of %q, %q, %q, %q",
			mode, ModeLocal, ModeStrict, ModeFallback, ModeMock)
	}
	return &Service{
		mode:           resolved,
		baseURL:        baseURL,
		probeTimeout:   probeTimeout,
		requestTimeout: requestTimeout,
		client:         &http.Client{},
		logger:         logger,
		status:         ServiceStatus{Mode: resolved},
	}, nil
}

// Status returns the most recently recorded probe status.
func (s *Service) Status() ServiceStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.status
}

func (s *Service) setStatus(st ServiceStatus) {
	s.mu.Lock()
	s.status = st
	s.mu.Unlock()
}

// CheckAvailable is the single reusable availability probe: GET {base}/health
// within probeTimeout. Available is true iff 200 <= status < 400. A transport
// error (refused, timeout, ...) is recorded as Available=false with the
// diagnostic in ServiceStatus.Error and the returned error is nil — the probe
// itself succeeded in determining unavailability. The only non-nil returned
// error is a malformed base URL (the request could not be constructed). It
// never panics.
func (s *Service) CheckAvailable() (ServiceStatus, error) {
	url := strings.TrimRight(s.baseURL, "/") + healthPath
	ctx, cancel := context.WithTimeout(context.Background(), s.probeTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		st := ServiceStatus{Available: false, Mode: s.mode, LastCheck: time.Now(), Error: err.Error()}
		s.setStatus(st)
		return st, err
	}

	resp, err := s.client.Do(req)
	if err != nil {
		st := ServiceStatus{Available: false, Mode: s.mode, LastCheck: time.Now(), Error: err.Error()}
		s.setStatus(st)
		return st, nil
	}
	defer resp.Body.Close()

	available := resp.StatusCode >= 200 && resp.StatusCode < 400
	errMsg := ""
	if !available {
		errMsg = fmt.Sprintf("health returned HTTP %d", resp.StatusCode)
	}
	st := ServiceStatus{Available: available, Mode: s.mode, LastCheck: time.Now(), Error: errMsg}
	s.setStatus(st)
	return st, nil
}

// Transcribe transcribes PCM16LE audio according to the resolved mode.
//
//   - service_strict / mock: probe first; unreachable → error
//     "stt service unreachable at <base>". Otherwise transcribe via the service;
//     a transport/JSON/HTTP failure is an error. (A 2xx response missing its
//     "text" field still yields FallbackTranscript with a nil error — parity.)
//   - service_with_fallback: unreachable OR request failure →
//     (FallbackTranscript, nil). Success → the normalized transcript.
func (s *Service) Transcribe(pcm []byte) (string, error) {
	switch s.mode {
	case ModeStrict, ModeMock:
		st, _ := s.CheckAvailable()
		if !st.Available {
			return "", fmt.Errorf("stt service unreachable at %s", s.baseURL)
		}
		return s.transcribeViaService(pcm)

	case ModeFallback:
		st, _ := s.CheckAvailable()
		if !st.Available {
			s.logger.Warn("stt service unreachable; falling back to fallback transcript")
			return FallbackTranscript, nil
		}
		text, err := s.transcribeViaService(pcm)
		if err != nil {
			s.logger.Warn("stt service request failed; falling back to fallback transcript", "error", err)
			return FallbackTranscript, nil
		}
		return text, nil

	default:
		// Unreachable: New validated the mode.
		return "", fmt.Errorf("stt: unknown mode %q", s.mode)
	}
}

// transcribeViaService wraps pcm in a WAV, POSTs it as a single multipart file
// part to /v1/audio/transcriptions within requestTimeout, and returns the
// normalized "text". Exactly one attempt — no retries.
func (s *Service) transcribeViaService(pcm []byte) (string, error) {
	wav := PCM16ToWAV(pcm, defaultSampleRate, defaultChannels)
	body, contentType := encodeMultipartFile("audio.wav", wav)

	url := strings.TrimRight(s.baseURL, "/") + transcriptionPath
	ctx, cancel := context.WithTimeout(context.Background(), s.requestTimeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("stt service transcription request failed: %w", err)
	}
	req.Header.Set("Content-Type", contentType)

	resp, err := s.client.Do(req)
	if err != nil {
		return "", fmt.Errorf("stt service transcription request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return "", fmt.Errorf("stt service transcription request failed: HTTP %d", resp.StatusCode)
	}
	payload, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", fmt.Errorf("stt service transcription request failed: %w", err)
	}

	var parsed struct {
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		return "", fmt.Errorf("stt service transcription request failed: %w", err)
	}
	if parsed.Text == nil {
		s.logger.Error("stt service response missing 'text'", "response", string(payload))
		return FallbackTranscript, nil
	}
	return NormalizeText(*parsed.Text), nil
}

// encodeMultipartFile builds a whisper.cpp-compatible multipart/form-data body
// holding exactly one file part, byte-identical in shape to the Python oracle's
// encode_multipart_file:
//
//	--{boundary}\r\n
//	Content-Disposition: form-data; name="file"; filename="{filename}"\r\n
//	Content-Type: audio/wav\r\n
//	\r\n
//	{content}
//	\r\n--{boundary}--\r\n
//
// The boundary is 16 crypto/rand bytes hex-encoded (32 lowercase hex chars), as
// pinned by the global constraints.
func encodeMultipartFile(filename string, content []byte) ([]byte, string) {
	var b [16]byte
	_, _ = rand.Read(b[:]) // crypto/rand: fills b with 16 random bytes
	boundary := hex.EncodeToString(b[:])

	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	// All errors below are impossible: the boundary is valid hex (SetBoundary)
	// and the writer target is an in-memory buffer (CreatePart, Close).
	_ = w.SetBoundary(boundary)
	header := make(textproto.MIMEHeader)
	header.Set("Content-Disposition", multipart.FileContentDisposition("file", filename))
	header.Set("Content-Type", "audio/wav")
	part, err := w.CreatePart(header)
	if err != nil {
		panic(err)
	}
	_, _ = part.Write(content)
	_ = w.Close()

	return buf.Bytes(), w.FormDataContentType()
}
