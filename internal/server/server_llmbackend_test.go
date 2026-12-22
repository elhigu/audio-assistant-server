package server

// Tests for the exposed LLM backend (Server.LLMBackend, the single value
// the TUI panel renders as "llm: <backend>"): the exposed string must match
// the ACTUAL wiring decision in every branch of the streaming-selection
// block — hermes when the streamer won, "lmstudio (fallback)" on the
// degraded path, "lmstudio" on the plain path, "" when nothing receives
// prompts. Hermetic: the fake Hermes gateway is a loopback httptest server.

import (
	"path/filepath"
	"testing"

	"audioserver/internal/config"
	"audioserver/internal/events"
	"audioserver/internal/llmrelay"
)

// TestBuild_LLMBackend_StreamingOn_Hermes pins the happy path: with the
// fake key + base_url the streamer wins, and the exposed backend is
// "hermes" — verified against the wiring itself (a published transcript
// really reaches the fake Hermes gateway).
func TestBuild_LLMBackend_StreamingOn_Hermes(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, nil))
	if got := srv.LLMBackend(); got != "hermes" {
		t.Errorf("LLMBackend() = %q, want %q with streaming on", got, "hermes")
	}
	// The wiring agrees: the streamer exists and receives the prompt.
	if srv.streamer == nil {
		t.Fatal("streamer nil with streaming fully configured — backend claim would be false")
	}
	// The no-run steer close reaches the gateway framed: the steer preamble
	// over the "[FINAL] "-marked transcript.
	transcript := "backend hermes check"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	fake.waitForRun(t, llmrelay.SteerStartInput(llmrelay.FinalInput(transcript)))
}

// TestBuild_LLMBackend_KeyMissing_LMStudioFallback pins the degraded path:
// streaming requested but the key unresolvable → the plain AutoSender is
// wired (and sends), the exposed backend is "lmstudio (fallback)", and the
// fake Hermes gateway receives nothing.
func TestBuild_LLMBackend_KeyMissing_LMStudioFallback(t *testing.T) {
	fake := newFakeHermes(t)
	missing := filepath.Join(t.TempDir(), "no-such-hermes.env")
	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.Hermes.EnvFile = missing
	}))
	if got := srv.LLMBackend(); got != "lmstudio (fallback)" {
		t.Errorf("LLMBackend() = %q, want %q on the key-missing fallback", got, "lmstudio (fallback)")
	}
	// The wiring agrees: no streamer, and the plain AutoSender really sends.
	if srv.streamer != nil {
		t.Error("streamer constructed on the fallback path — backend claim would be false")
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil on the fallback path")
	}
	transcript := "backend fallback check"
	srv.Bus.Publish(events.Event{EventType: "speech_detected", Transcription: &transcript})
	waitFor(t, "fallback AutoSender attempt", func() bool {
		return srv.autoSend.Status().SentCount == 1
	})
	if len(fake.requests()) != 0 {
		t.Error("fake Hermes gateway received a request on the fallback path")
	}
}

// TestBuild_LLMBackend_BaseURLEmpty_LMStudioFallback pins the second
// degraded path (key resolves, base_url unconfigured) to the same value.
func TestBuild_LLMBackend_BaseURLEmpty_LMStudioFallback(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.Hermes.BaseURL = ""
	}))
	if got := srv.LLMBackend(); got != "lmstudio (fallback)" {
		t.Errorf("LLMBackend() = %q, want %q on the base_url fallback", got, "lmstudio (fallback)")
	}
	if srv.streamer != nil {
		t.Error("streamer constructed with an empty hermes base_url")
	}
}

// TestBuild_LLMBackend_StreamPiecesOff_PlainLMStudio pins the non-streaming
// path: streaming never requested → the plain AutoSender (LM Studio), with
// NO fallback annotation (nothing degraded).
func TestBuild_LLMBackend_StreamPiecesOff_PlainLMStudio(t *testing.T) {
	fake := newFakeHermes(t)
	srv := newServer(t, streamingConfig(t, fake, func(cfg *config.Config) {
		cfg.LLM.StreamPieces = false
	}))
	if got := srv.LLMBackend(); got != "lmstudio" {
		t.Errorf("LLMBackend() = %q, want %q with stream_pieces off", got, "lmstudio")
	}
	if srv.autoSend == nil {
		t.Fatal("autoSend nil — the plain sender must back the 'lmstudio' claim")
	}
}

// TestBuild_LLMBackend_Disabled_Empty pins the off state: with no auto-send
// wired, no LLM receives prompts and the backend stays empty (the TUI panel
// renders no backend line).
func TestBuild_LLMBackend_Disabled_Empty(t *testing.T) {
	srv := newServer(t, nil) // testConfig: LLM disabled by default
	if got := srv.LLMBackend(); got != "" {
		t.Errorf("LLMBackend() = %q, want %q with the LLM relay disabled", got, "")
	}
	if srv.autoSend != nil {
		t.Error("autoSend wired with the LLM relay disabled")
	}
}
