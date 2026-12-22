// Package mockserver provides a mock Whisper-compatible HTTP STT server for
// tests — a port of the Python oracle's MockSTTServer
// (src/audio_server/services/whisper_service.py).
//
// It implements the same two endpoints and wire contract the real service does:
//
//	GET  /health                    → 200 {"status":"ok","model":"mock-whisper"}
//	POST /v1/audio/transcriptions   → 200 {"text": <by filename>, "task":"transcribe"}
//
// Transcripts are keyed by the multipart filename (the fixture-mapping hook),
// with a default for anything else. The server records the last request's count,
// Content-Type, and decoded WAV bytes so tests can assert the client's wire
// format. It is a real *httptest.Server wrapper (embedded), so it binds an
// ephemeral loopback port and is reusable by Task 12 (orchestrator) and Task 16
// (e2e replay). Importing net/http/httptest from non-test code is intentional
// here so the mock is importable.
package mockserver

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
)

const (
	healthPath         = "/health"
	transcriptionPath  = "/v1/audio/transcriptions"
	maxMultipartMemory = 32 << 20 // 32 MiB
)

// healthResponse is the /health payload. Field order matches the oracle's
// json.dumps({"status": ..., "model": ...}).
type healthResponse struct {
	Status string `json:"status"`
	Model  string `json:"model"`
}

// transcribeResponse is the /v1/audio/transcriptions payload. Field order
// matches the oracle's json.dumps({"text": ..., "task": ...}).
type transcribeResponse struct {
	Text string `json:"text"`
	Task string `json:"task"`
}

// Server is a running mock STT server. It embeds *httptest.Server, so callers
// get .URL (the base URL to point an stt.Service at) and .Close().
type Server struct {
	*httptest.Server

	mu          sync.Mutex
	transcripts map[string]string // immutable after construction
	defaultText string

	requestCount    int
	lastContentType string
	lastWAVBytes    []byte
}

// New returns a running mock server whose every transcription request replies
// with defaultText. The caller must Close it.
func New(defaultText string) *Server {
	return NewWithTranscripts(nil, defaultText)
}

// NewWithTranscripts returns a running mock server that replies with
// transcripts[filename] for a known filename and defaultText otherwise. The
// caller must Close it.
func NewWithTranscripts(transcripts map[string]string, defaultText string) *Server {
	s := &Server{transcripts: transcripts, defaultText: defaultText}
	s.Server = httptest.NewServer(http.HandlerFunc(s.handle))
	return s
}

// RequestCount returns how many transcription POSTs the server has served.
func (s *Server) RequestCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.requestCount
}

// LastContentType returns the Content-Type header of the most recent
// transcription POST ("" if none yet).
func (s *Server) LastContentType() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lastContentType
}

// LastWAVBytes returns the decoded file part (the WAV container) of the most
// recent transcription POST (nil if none yet or the body was unparseable).
func (s *Server) LastWAVBytes() []byte {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lastWAVBytes
}

func (s *Server) handle(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet && r.URL.Path == healthPath {
		writeJSON(w, http.StatusOK, healthResponse{Status: "ok", Model: "mock-whisper"})
		return
	}
	if r.Method == http.MethodPost && r.URL.Path == transcriptionPath {
		s.handleTranscription(w, r)
		return
	}
	http.NotFound(w, r)
}

// handleTranscription parses the single file part, records the request, and
// replies with the transcript keyed by filename (or the default). It always
// returns 200 and always counts the request, mirroring the oracle's tolerant
// _parse_multipart_file (which yields (None, None) on malformed bodies).
func (s *Server) handleTranscription(w http.ResponseWriter, r *http.Request) {
	contentType := r.Header.Get("Content-Type")
	var filename string
	var wavBytes []byte
	if err := r.ParseMultipartForm(maxMultipartMemory); err == nil && r.MultipartForm != nil {
		if files := r.MultipartForm.File["file"]; len(files) > 0 {
			fh := files[0]
			filename = fh.Filename
			if f, err := fh.Open(); err == nil {
				wavBytes, _ = io.ReadAll(f)
				_ = f.Close()
			}
		}
	}

	s.mu.Lock()
	s.requestCount++
	s.lastContentType = contentType
	s.lastWAVBytes = wavBytes
	s.mu.Unlock()

	text := s.defaultText
	if t, ok := s.transcripts[filename]; ok {
		text = t
	}
	writeJSON(w, http.StatusOK, transcribeResponse{Text: text, Task: "transcribe"})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	body, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}
