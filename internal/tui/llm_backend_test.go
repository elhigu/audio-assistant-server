package tui

// Tests for the LLM panel "llm: <backend>" line: the server's Build-time
// backend decision ("hermes" / "lmstudio" / "lmstudio (fallback)") is
// threaded through Options.LLMBackend (a static string seam) and rendered
// verbatim next to the send-mode line; an empty/zero seam renders nothing
// (the existing behavior preserved).

import (
	"strings"
	"testing"

	"github.com/muesli/termenv"
)

func TestView_LLMBackendLine(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// Both decided backends render verbatim, alongside the send-mode line
	// when that seam is also set (streaming on).
	for _, backend := range []string{"hermes", "lmstudio", "lmstudio (fallback)"} {
		v := plainModel(t, 80, 24, func(o *Options) {
			o.LLMBackend = backend
			o.SendMode = func() string { return "steer" }
		}).View()
		if !strings.Contains(v, "llm: "+backend) {
			t.Errorf("LLM panel missing %q in:\n%s", "llm: "+backend, v)
		}
		if !strings.Contains(v, "send: steer") {
			t.Errorf("LLM panel lost the send line with the backend set in:\n%s", v)
		}
	}
}

func TestView_LLMBackendNilSeamRendersNothing(t *testing.T) {
	forceProfile(t, termenv.Ascii)
	// Zero seam (backend never wired): no "llm:" line — the pre-existing
	// rendering, byte for byte.
	v := plainModel(t, 80, 24, func(o *Options) { o.LLMBackend = "" }).View()
	if strings.Contains(v, "llm: ") {
		t.Errorf("LLM panel renders a backend line with the seam empty in:\n%s", v)
	}
	// The send-mode line still follows its own rule: rendered only when the
	// captured mode is non-empty.
	v = plainModel(t, 80, 24, func(o *Options) {
		o.LLMBackend = ""
		o.SendMode = nil
	}).View()
	if strings.Contains(v, "send:") || strings.Contains(v, "llm: ") {
		t.Errorf("LLM panel renders send/backend lines with both seams unset in:\n%s", v)
	}
}
