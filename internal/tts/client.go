// Package tts is a minimal client for Supertonic text-to-speech servers,
// speaking two wire dialects selected by Config.API: "native" (the default)
// POSTs the fenced spoken text plus a sampling knob set to the Supertonic
// native endpoint (POST /v1/tts, field "lang"/"steps"); "openai" POSTs the
// audio.cpp OpenAI-compatible endpoint (POST /v1/audio/speech, fields
// "language"/"num_inference_steps" plus a required "model"). Both answer
// with a RIFF/WAVE body (16-bit mono PCM — Supertonic 3 emits 44.1 kHz
// WAV); the client strips the header and returns the PCM payload with its
// actual sample rate. A non-RIFF body (an older engine answering with raw
// PCM16LE, e.g. Kokoro-FastAPI) falls back to passthrough at
// DefaultSampleRate — that engine is no longer reachable through this
// client, the fallback is kept only for odd responses. Errors are body-free
// (the upstream error body may echo request details); callers only need the
// status code.
package tts

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// DefaultSampleRate is the rate assumed for a RAW PCM fallback body (a
// server that answers with bare PCM16LE instead of WAV). WAV responses
// carry their own rate from the parsed header. NOTE: this is NOT the rate
// the production speaker plays at — playback.SpeakerRate is 44100
// (Supertonic 3's native WAV rate), so a 24 kHz fallback body UPSAMPLES
// at enqueue (linear interpolation is artifact-tolerant upsampling).
const DefaultSampleRate = 24000

// defaultTimeoutSeconds bounds one synthesis request when the config leaves
// it unset or too small: CPU-side TTS can take well over a minute for long
// replies, and a too-short timeout would fail every synthesis identically.
const defaultTimeoutSeconds = 120

// Config is the resolved TTS settings (from the config package's tts:
// section). BaseURL is the server's API root, e.g.
// http://127.0.0.1:7788/v1 (native) or http://127.0.0.1:7799/v1 (audio.cpp
// OpenAI-compatible); the client POSTs <BaseURL>/tts or <BaseURL>/audio/speech.
type Config struct {
	BaseURL string
	// API selects the wire dialect: "" or "native" = Supertonic native
	// /v1/tts; "openai" = audio.cpp OpenAI-compatible /v1/audio/speech.
	API string
	// Model names the server's loaded model. The native /v1/tts request
	// does not carry it; the openai dialect requires it (the server 400s
	// without it or with an unknown id). It exists so config validation
	// can reject an enabled-but-unconfigured setup.
	Model string
	Voice string
	// Language is an optional per-request language hint (e.g. "fi", sent
	// as "lang" on the native dialect, "language" on openai). Empty
	// omits it.
	Language string
	// Steps is the DEFAULT flow-matching step count (the "steps" /
	// "num_inference_steps" parameter) used when Synthesize's per-request steps is <= 0; if
	// this is also <= 0 the field is omitted and the server applies its
	// default. (speakback passes an explicit per-request count: the
	// first chunk at the latency-focused steps, later chunks at the
	// higher-quality steps_rest.)
	Steps          int
	TimeoutSeconds int
}

// StatusError is the typed non-200 answer. It is deliberately body-free
// (hermes client convention): the upstream error body may echo request
// details, and error strings must never leak them.
type StatusError struct {
	StatusCode int
}

func (e *StatusError) Error() string {
	return fmt.Sprintf("tts: server status %d", e.StatusCode)
}

// Client synthesizes text via the Supertonic native /tts endpoint.
// It holds no credentials (the local TTS services are unauthenticated);
// concurrency control is the playback queue's job, not the client's — the
// client is safe for concurrent use regardless.
type Client struct {
	cfg     Config
	http    *http.Client
	timeout time.Duration
}

// New resolves the config into a Client. Timeouts below the default are
// clamped UP to it (explicit values above the default are kept): a
// mis-set small timeout fails every synthesis and nothing else can help.
func New(cfg Config) *Client {
	timeout := cfg.TimeoutSeconds
	if timeout < defaultTimeoutSeconds {
		timeout = defaultTimeoutSeconds
	}
	return &Client{
		cfg:     cfg,
		http:    &http.Client{Timeout: time.Duration(timeout) * time.Second},
		timeout: time.Duration(timeout) * time.Second,
	}
}

// ttsRequest is the Supertonic native /v1/tts request shape. Lang and
// Steps are omitted when empty / <= 0 so the server applies its own
// defaults.
type ttsRequest struct {
	Text           string `json:"text"`
	Voice          string `json:"voice"`
	Lang           string `json:"lang,omitempty"`
	Steps          int    `json:"steps,omitempty"`
	ResponseFormat string `json:"response_format"`
}

// openAIRequest is the audio.cpp OpenAI-compatible /v1/audio/speech
// request shape. The server REQUIRES Model (400 without it, or with an
// unknown id) and recognizes "language" (NOT the native dialect's
// "lang"); "speed" exists but is intentionally NOT sent — the server
// default 1.05 matches the Python engine's default.
type openAIRequest struct {
	Model             string `json:"model"`
	Input             string `json:"input"`
	Voice             string `json:"voice"`
	Language          string `json:"language,omitempty"`
	NumInferenceSteps int    `json:"num_inference_steps,omitempty"`
	ResponseFormat    string `json:"response_format"`
}

// Synthesize posts text to the configured dialect's endpoint (native
// /tts, openai /audio/speech) and returns the PCM16LE payload
// plus its sample rate (from the WAV header, or DefaultSampleRate for a raw
// PCM fallback body). steps is the per-request flow-matching step count:
// <= 0 falls back to Config.Steps, and <= 0 there omits the field (the
// server default applies) — as before. A non-200 answer maps to
// *StatusError; transport and decode failures map to plain errors.
func (c *Client) Synthesize(ctx context.Context, text string, steps int) ([]byte, int, error) {
	if steps <= 0 {
		steps = c.cfg.Steps
	}
	if steps <= 0 {
		steps = 0 // omitempty drops the key; the server default applies
	}
	endpoint := "/tts"
	var payload []byte
	var err error
	if c.cfg.API == "openai" {
		endpoint = "/audio/speech"
		payload, err = json.Marshal(openAIRequest{
			Model:             c.cfg.Model,
			Input:             text,
			Voice:             c.cfg.Voice,
			Language:          c.cfg.Language,
			NumInferenceSteps: steps,
			ResponseFormat:    "wav",
		})
	} else {
		payload, err = json.Marshal(ttsRequest{
			Text:           text,
			Voice:          c.cfg.Voice,
			Lang:           c.cfg.Language,
			Steps:          steps,
			ResponseFormat: "wav",
		})
	}
	if err != nil {
		return nil, 0, fmt.Errorf("tts: encode request: %w", err)
	}
	// Trim the trailing slash (same rule the Hermes client
	// uses): BaseURL "http://host:8880/v1/" must not produce a
	// double-slash path that typical servers answer 404 for.
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(c.cfg.BaseURL, "/")+endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, 0, fmt.Errorf("tts: build request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.http.Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("tts: synthesize: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, 0, &StatusError{StatusCode: resp.StatusCode}
	}
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, 0, fmt.Errorf("tts: read response: %w", err)
	}
	pcm, rate, perr := parseWAV(body)
	if perr == nil {
		return pcm, rate, nil
	}
	if errors.Is(perr, errNotRIFF) {
		// Backward compatibility: an engine answering with bare PCM16LE
		// (Kokoro-FastAPI, response_format pcm) — passthrough at the
		// assumed default rate.
		return body, DefaultSampleRate, nil
	}
	return nil, 0, perr
}

// errNotRIFF marks a body that simply is not a RIFF/WAVE container (the raw
// PCM fallback signal), as opposed to a malformed WAV (a hard error).
var errNotRIFF = errors.New("tts: response is not RIFF/WAVE")

// parseWAV extracts the PCM16LE payload and sample rate from a RIFF/WAVE
// body. It walks the chunk list (skipping unknown chunks such as LIST),
// requires a canonical 16-byte "fmt " chunk with PCM format 1, mono,
// 16-bit and a positive sample rate, and returns the first "data" chunk's
// bytes. A chunk declared with the streaming placeholder size 0xFFFFFFFF
// runs to the end of the body. A body that does not start with RIFF…WAVE
// yields errNotRIFF; a truncated or malformed WAV yields a descriptive
// error.
func parseWAV(body []byte) ([]byte, int, error) {
	if len(body) < 12 || string(body[0:4]) != "RIFF" || string(body[8:12]) != "WAVE" {
		return nil, 0, errNotRIFF
	}
	var (
		haveFmt  bool
		haveData bool
		rate     int
		payload  []byte
	)
	for off := 12; off+8 <= len(body); {
		id := string(body[off : off+4])
		declared := binary.LittleEndian.Uint32(body[off+4 : off+8])
		size := int(declared)
		if declared == 0xFFFFFFFF {
			// Streaming placeholder: a server streaming the
			// WAV announces an unknown-length chunk with 0xFFFFFFFF —
			// it means "rest of the body", NOT a truncated chunk.
			size = len(body) - off - 8
		} else if size < 0 || off+8+size > len(body) {
			return nil, 0, fmt.Errorf("tts: truncated WAV chunk %q (declared %d bytes, %d available)", id, size, len(body)-off-8)
		}
		data := body[off+8 : off+8+size]
		switch {
		case id == "fmt " && !haveFmt:
			if size < 16 {
				return nil, 0, fmt.Errorf("tts: WAV fmt chunk too small (%d bytes, want >= 16)", size)
			}
			format := int(binary.LittleEndian.Uint16(data[0:2]))
			channels := int(binary.LittleEndian.Uint16(data[2:4]))
			sampleRate := int(binary.LittleEndian.Uint32(data[4:8]))
			bits := int(binary.LittleEndian.Uint16(data[14:16]))
			if format != 1 {
				return nil, 0, fmt.Errorf("tts: unsupported WAV format %d (want PCM 1)", format)
			}
			if bits != 16 {
				return nil, 0, fmt.Errorf("tts: unsupported WAV bit depth %d (want 16)", bits)
			}
			if channels != 1 {
				return nil, 0, fmt.Errorf("tts: unsupported WAV channel count %d (want mono)", channels)
			}
			if sampleRate <= 0 {
				return nil, 0, fmt.Errorf("tts: invalid WAV sample rate %d", sampleRate)
			}
			rate = sampleRate
			haveFmt = true
		case id == "data" && !haveData:
			payload = data
			haveData = true
		}
		// Chunks are word-aligned: an odd size is padded with one byte.
		off += 8 + size + size%2
	}
	if !haveFmt {
		return nil, 0, errors.New("tts: WAV missing fmt chunk")
	}
	if !haveData {
		return nil, 0, errors.New("tts: WAV missing data chunk")
	}
	return payload, rate, nil
}
