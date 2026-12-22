package config

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
)

// captureHandler records slog output so tests can assert on warnings.
type captureHandler struct {
	mu    sync.Mutex
	lines []string
}

func (h *captureHandler) Enabled(context.Context, slog.Level) bool { return true }

func (h *captureHandler) Handle(_ context.Context, r slog.Record) error {
	var b strings.Builder
	fmt.Fprintf(&b, "%s %s", r.Level, r.Message)
	r.Attrs(func(a slog.Attr) bool {
		fmt.Fprintf(&b, " %s=%v", a.Key, a.Value)
		return true
	})
	h.mu.Lock()
	h.lines = append(h.lines, b.String())
	h.mu.Unlock()
	return nil
}

func (h *captureHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *captureHandler) WithGroup(string) slog.Handler      { return h }

func (h *captureHandler) contains(substr string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	for _, l := range h.lines {
		if strings.Contains(l, substr) {
			return true
		}
	}
	return false
}

// captureLogs installs a capturing slog default handler for the duration of t.
func captureLogs(t *testing.T) *captureHandler {
	t.Helper()
	h := &captureHandler{}
	old := slog.Default()
	slog.SetDefault(slog.New(h))
	t.Cleanup(func() { slog.SetDefault(old) })
	return h
}

func writeConfig(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write config: %v", err)
	}
	return path
}

// TestDefaults_MatchPythonOracle pins every built-in default against the
// Python oracle. STT mode/base follow src/audio_server/config.py ("local" /
// "http://127.0.0.1:9000") per the controller ruling: Go Defaults() matches
// the Python CODE defaults; the repo's config/config.yaml ships
// "service_with_fallback"/"http://127.0.0.1:9899" and stays an operator
// override applied through Load.
func TestDefaults_MatchPythonOracle(t *testing.T) {
	cfg := Defaults()

	tests := []struct {
		name  string
		check func(*testing.T, *Config)
	}{
		{"wake_phrase", func(t *testing.T, c *Config) {
			if c.WakePhrase != "Hey Jarvis" {
				t.Errorf("WakePhrase = %q, want %q", c.WakePhrase, "Hey Jarvis")
			}
		}},
		{"wakeword", func(t *testing.T, c *Config) {
			if c.Wakeword.Backend != "openwakeword" {
				t.Errorf("Wakeword.Backend = %q, want %q", c.Wakeword.Backend, "openwakeword")
			}
			if c.Wakeword.Threshold != 0.5 {
				t.Errorf("Wakeword.Threshold = %v, want 0.5", c.Wakeword.Threshold)
			}
			if c.Wakeword.CooldownSeconds != 2.0 {
				t.Errorf("Wakeword.CooldownSeconds = %v, want 2.0", c.Wakeword.CooldownSeconds)
			}
		}},
		{"udp", func(t *testing.T, c *Config) {
			if c.UDP.Host != "0.0.0.0" {
				t.Errorf("UDP.Host = %q, want %q", c.UDP.Host, "0.0.0.0")
			}
			if c.UDP.Port != 5005 {
				t.Errorf("UDP.Port = %d, want 5005", c.UDP.Port)
			}
		}},
		{"microphone", func(t *testing.T, c *Config) {
			if c.Microphone.Enabled {
				t.Error("Microphone.Enabled = true, want false")
			}
			if c.Microphone.DeviceIndex != nil {
				t.Errorf("Microphone.DeviceIndex = %v, want nil", *c.Microphone.DeviceIndex)
			}
			if c.Microphone.SampleRate != 16000 {
				t.Errorf("Microphone.SampleRate = %d, want 16000", c.Microphone.SampleRate)
			}
		}},
		{"speaker_id", func(t *testing.T, c *Config) {
			if c.SpeakerID.AcceptThreshold != 0.80 {
				t.Errorf("SpeakerID.AcceptThreshold = %v, want 0.80", c.SpeakerID.AcceptThreshold)
			}
		}},
		{"stt", func(t *testing.T, c *Config) {
			if c.STT.Mode != "local" {
				t.Errorf("STT.Mode = %q, want %q (Python code default)", c.STT.Mode, "local")
			}
			if c.STT.LocalModel != "tiny" {
				t.Errorf("STT.LocalModel = %q, want %q", c.STT.LocalModel, "tiny")
			}
			if c.STT.LocalModelPath != nil {
				t.Errorf("STT.LocalModelPath = %v, want nil", *c.STT.LocalModelPath)
			}
			if c.STT.ServiceBaseURL != "http://127.0.0.1:9000" {
				t.Errorf("STT.ServiceBaseURL = %q, want %q (Python code default)", c.STT.ServiceBaseURL, "http://127.0.0.1:9000")
			}
			if c.STT.ProbeTimeoutSeconds != 2.0 {
				t.Errorf("STT.ProbeTimeoutSeconds = %v, want 2.0", c.STT.ProbeTimeoutSeconds)
			}
			// Wyoming streaming STT is OFF by default: empty URL, no pinned
			// language, zero timeout (the server resolves <= 0 to the pinned
			// STT request timeout).
			if c.STT.WyomingURL != "" {
				t.Errorf("STT.WyomingURL = %q, want %q (feature off by default)", c.STT.WyomingURL, "")
			}
			if c.STT.WyomingLanguage != "" {
				t.Errorf("STT.WyomingLanguage = %q, want %q (server auto-detects by default)", c.STT.WyomingLanguage, "")
			}
			if c.STT.WyomingTimeoutSeconds != 0 {
				t.Errorf("STT.WyomingTimeoutSeconds = %v, want 0 (resolve-to-default sentinel)", c.STT.WyomingTimeoutSeconds)
			}
		}},
		{"api", func(t *testing.T, c *Config) {
			if c.API.Host != "127.0.0.1" {
				t.Errorf("API.Host = %q, want %q", c.API.Host, "127.0.0.1")
			}
			if c.API.Port != 8080 {
				t.Errorf("API.Port = %d, want 8080", c.API.Port)
			}
		}},
		{"state", func(t *testing.T, c *Config) {
			if c.State.RecentEventsMax != 50 {
				t.Errorf("State.RecentEventsMax = %d, want 50", c.State.RecentEventsMax)
			}
			if c.State.RecentErrorsMax != 20 {
				t.Errorf("State.RecentErrorsMax = %d, want 20", c.State.RecentErrorsMax)
			}
		}},
		{"endpointing", func(t *testing.T, c *Config) {
			if c.Endpointing.VadModelPath != "" {
				t.Errorf("Endpointing.VadModelPath = %q, want %q", c.Endpointing.VadModelPath, "")
			}
			if c.Endpointing.VadThreshold != 0.5 {
				t.Errorf("Endpointing.VadThreshold = %v, want 0.5", c.Endpointing.VadThreshold)
			}
			if c.Endpointing.MinSpeechMS != 250 {
				t.Errorf("Endpointing.MinSpeechMS = %d, want 250", c.Endpointing.MinSpeechMS)
			}
			if c.Endpointing.SilenceThresholdSeconds != 2.0 {
				t.Errorf("Endpointing.SilenceThresholdSeconds = %v, want 2.0", c.Endpointing.SilenceThresholdSeconds)
			}
			if c.Endpointing.MaxUtteranceSeconds != 30.0 {
				t.Errorf("Endpointing.MaxUtteranceSeconds = %v, want 30.0", c.Endpointing.MaxUtteranceSeconds)
			}
			if c.Endpointing.MaxWaitForSpeechSeconds != 10.0 {
				t.Errorf("Endpointing.MaxWaitForSpeechSeconds = %v, want 10.0", c.Endpointing.MaxWaitForSpeechSeconds)
			}
			if c.Endpointing.MaxAutoContinuations != 6 {
				t.Errorf("Endpointing.MaxAutoContinuations = %d, want 6", c.Endpointing.MaxAutoContinuations)
			}
			if c.Endpointing.PreRollSeconds != 1.0 {
				t.Errorf("Endpointing.PreRollSeconds = %v, want 1.0", c.Endpointing.PreRollSeconds)
			}
		}},
		{"semantic", func(t *testing.T, c *Config) {
			if c.Semantic.Enabled {
				t.Error("Semantic.Enabled = true, want false")
			}
			if c.Semantic.SmartTurnModelPath != "" {
				t.Errorf("Semantic.SmartTurnModelPath = %q, want %q", c.Semantic.SmartTurnModelPath, "")
			}
			if c.Semantic.SmartTurnThreshold != 0.5 {
				t.Errorf("Semantic.SmartTurnThreshold = %v, want 0.5", c.Semantic.SmartTurnThreshold)
			}
			if !reflect.DeepEqual(c.Semantic.EndKeywords, []string{"over", "loppu"}) {
				t.Errorf("Semantic.EndKeywords = %v, want [over loppu]", c.Semantic.EndKeywords)
			}
			if c.Semantic.KeywordSilenceSeconds != 0.3 {
				t.Errorf("Semantic.KeywordSilenceSeconds = %v, want 0.3", c.Semantic.KeywordSilenceSeconds)
			}
			if c.Semantic.LLMCheckEnabled {
				t.Error("Semantic.LLMCheckEnabled = true, want false")
			}
		}},
		{"llm", func(t *testing.T, c *Config) {
			if c.LLM.Enabled {
				t.Error("LLM.Enabled = true, want false")
			}
			if c.LLM.BaseURL != "http://127.0.0.1:1234/v1" {
				t.Errorf("LLM.BaseURL = %q, want %q", c.LLM.BaseURL, "http://127.0.0.1:1234/v1")
			}
			if c.LLM.Model != "" {
				t.Errorf("LLM.Model = %q, want %q", c.LLM.Model, "")
			}
			if c.LLM.AutoSend {
				t.Error("LLM.AutoSend = true, want false (built-in default: no auto-send)")
			}
			if c.LLM.StreamPieces {
				t.Error("LLM.StreamPieces = true, want false (built-in default: no streaming pieces)")
			}
		}},
		{"orchestrator", func(t *testing.T, c *Config) {
			if c.Orchestrator.MaxDevices != 16 {
				t.Errorf("Orchestrator.MaxDevices = %d, want 16", c.Orchestrator.MaxDevices)
			}
			if c.Orchestrator.DeviceIdleEvictSeconds != 30.0 {
				t.Errorf("Orchestrator.DeviceIdleEvictSeconds = %v, want 30.0", c.Orchestrator.DeviceIdleEvictSeconds)
			}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) { tt.check(t, cfg) })
	}

	if err := cfg.Validate(); err != nil {
		t.Errorf("Defaults().Validate() = %v, want nil", err)
	}
}

// TestLoad_AutoSend pins the llm.auto_send knob: absent → false (the zero
// value keeps parity — no auto-send unless configured), explicit true →
// true, parsed through the normal defaults-merge path.
func TestLoad_AutoSend(t *testing.T) {
	path := writeConfig(t, `
llm:
  enabled: true
  auto_send: true
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if !cfg.LLM.AutoSend {
		t.Error("LLM.AutoSend = false, want true (explicit auto_send: true)")
	}

	// Absent key → default false even with the section present.
	path2 := writeConfig(t, `
llm:
  enabled: true
`)
	cfg2, err := Load(path2)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path2, err)
	}
	if cfg2.LLM.AutoSend {
		t.Error("LLM.AutoSend = true, want false (absent key keeps the built-in default)")
	}
}

// TestLoad_StreamPieces pins the llm.stream_pieces knob: absent → false
// (spec parity — streaming pieces off unless configured), explicit true →
// true, parsed through the normal defaults-merge path. The flag is inert
// without llm.enabled && llm.auto_send (no validation error either way).
func TestLoad_StreamPieces(t *testing.T) {
	path := writeConfig(t, `
llm:
  enabled: true
  auto_send: true
  stream_pieces: true
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if !cfg.LLM.StreamPieces {
		t.Error("LLM.StreamPieces = false, want true (explicit stream_pieces: true)")
	}

	// Absent key → default false even with the section present, and no
	// validation error when the flag is off while auto_send is on.
	path2 := writeConfig(t, `
llm:
  enabled: true
  auto_send: true
`)
	cfg2, err := Load(path2)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path2, err)
	}
	if cfg2.LLM.StreamPieces {
		t.Error("LLM.StreamPieces = true, want false (absent key keeps the built-in default)")
	}
}

// TestLoad_WyomingSTTKeys pins the three wyoming streaming-STT keys: they
// parse through the normal defaults-merge path, and absent keys keep the
// built-in defaults (empty URL = feature off, empty language = server
// auto-detect, zero timeout = resolve to the pinned STT request timeout).
func TestLoad_WyomingSTTKeys(t *testing.T) {
	path := writeConfig(t, `
stt:
  mode: service_with_fallback
  wyoming_url: "tcp://127.0.0.1:10300"
  wyoming_language: "fi"
  wyoming_timeout_seconds: 7.5
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if cfg.STT.WyomingURL != "tcp://127.0.0.1:10300" {
		t.Errorf("STT.WyomingURL = %q, want %q", cfg.STT.WyomingURL, "tcp://127.0.0.1:10300")
	}
	if cfg.STT.WyomingLanguage != "fi" {
		t.Errorf("STT.WyomingLanguage = %q, want %q", cfg.STT.WyomingLanguage, "fi")
	}
	if cfg.STT.WyomingTimeoutSeconds != 7.5 {
		t.Errorf("STT.WyomingTimeoutSeconds = %v, want 7.5", cfg.STT.WyomingTimeoutSeconds)
	}
	// Siblings inside the overridden section keep their defaults.
	if cfg.STT.Mode != "service_with_fallback" || cfg.STT.ProbeTimeoutSeconds != 2.0 {
		t.Errorf("stt siblings lost defaults: mode=%q probe=%v", cfg.STT.Mode, cfg.STT.ProbeTimeoutSeconds)
	}

	// Absent wyoming keys → built-in defaults (feature off).
	path2 := writeConfig(t, `
stt:
  mode: mock
`)
	cfg2, err := Load(path2)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path2, err)
	}
	if cfg2.STT.WyomingURL != "" || cfg2.STT.WyomingLanguage != "" || cfg2.STT.WyomingTimeoutSeconds != 0 {
		t.Errorf("wyoming defaults not kept: url=%q lang=%q timeout=%v",
			cfg2.STT.WyomingURL, cfg2.STT.WyomingLanguage, cfg2.STT.WyomingTimeoutSeconds)
	}

	// A negative timeout is accepted by Validate (the server resolves <= 0
	// to the pinned STT request timeout).
	path3 := writeConfig(t, `
stt:
  wyoming_timeout_seconds: -1
`)
	cfg3, err := Load(path3)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path3, err)
	}
	if cfg3.STT.WyomingTimeoutSeconds != -1 {
		t.Errorf("STT.WyomingTimeoutSeconds = %v, want -1 (validated as-is)", cfg3.STT.WyomingTimeoutSeconds)
	}
}

func TestDefaults_IndependentCopies(t *testing.T) {
	a, b := Defaults(), Defaults()
	a.WakePhrase = "mutated"
	a.Semantic.EndKeywords[0] = "mutated"
	if b.WakePhrase != "Hey Jarvis" || b.Semantic.EndKeywords[0] != "over" {
		t.Errorf("Defaults() calls share state: second call returns %q / %v", b.WakePhrase, b.Semantic.EndKeywords)
	}
}

func TestLoad_DeepMerge(t *testing.T) {
	path := writeConfig(t, `
wakeword:
  threshold: 0.9
stt:
  mode: mock
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}

	// Overridden key inside a section.
	if cfg.Wakeword.Threshold != 0.9 {
		t.Errorf("Wakeword.Threshold = %v, want 0.9 (overridden)", cfg.Wakeword.Threshold)
	}
	// Untouched siblings inside the overridden section keep defaults.
	if cfg.Wakeword.Backend != "openwakeword" {
		t.Errorf("Wakeword.Backend = %q, want %q (deep-merged default)", cfg.Wakeword.Backend, "openwakeword")
	}
	if cfg.Wakeword.CooldownSeconds != 2.0 {
		t.Errorf("Wakeword.CooldownSeconds = %v, want 2.0 (deep-merged default)", cfg.Wakeword.CooldownSeconds)
	}
	// Section-level override leaves the rest of that section default.
	if cfg.STT.Mode != "mock" {
		t.Errorf("STT.Mode = %q, want %q (overridden)", cfg.STT.Mode, "mock")
	}
	if cfg.STT.ServiceBaseURL != "http://127.0.0.1:9000" {
		t.Errorf("STT.ServiceBaseURL = %q, want default (untouched)", cfg.STT.ServiceBaseURL)
	}
	// Sections absent from the YAML are entirely default.
	if cfg.WakePhrase != "Hey Jarvis" || cfg.API.Port != 8080 {
		t.Errorf("untouched sections lost defaults: WakePhrase=%q API.Port=%d", cfg.WakePhrase, cfg.API.Port)
	}
}

// TestDeepMerge_Semantics mirrors _merge_configs from src/audio_server/config.py:
// recurse only when both sides are maps; a non-dict value replaces the whole
// subtree; unknown keys are added; the base is never mutated.
func TestDeepMerge_Semantics(t *testing.T) {
	base := map[string]any{
		"sub":    map[string]any{"a": 1.0, "b": 2.0},
		"scalar": "x",
	}

	t.Run("recurse_when_both_maps", func(t *testing.T) {
		got := deepMerge(base, map[string]any{
			"sub":    map[string]any{"b": 3.0, "new": true},
			"scalar": "y",
			"added":  1,
		})
		want := map[string]any{
			"sub":    map[string]any{"a": 1.0, "b": 3.0, "new": true},
			"scalar": "y",
			"added":  1,
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("deepMerge = %v, want %v", got, want)
		}
		if !reflect.DeepEqual(base["sub"], map[string]any{"a": 1.0, "b": 2.0}) {
			t.Errorf("deepMerge mutated base: %v", base["sub"])
		}
	})

	t.Run("non_dict_replaces_whole_subtree", func(t *testing.T) {
		got := deepMerge(base, map[string]any{"sub": 5})
		if !reflect.DeepEqual(got["sub"], 5) {
			t.Errorf("deepMerge sub = %v, want 5 (whole subtree replaced)", got["sub"])
		}
		gotList := deepMerge(base, map[string]any{"sub": []any{"x"}})
		if !reflect.DeepEqual(gotList["sub"], []any{"x"}) {
			t.Errorf("deepMerge sub = %v, want [x] (list replaces subtree)", gotList["sub"])
		}
		// Finding 13 (intentional change to this pin): nil no longer
		// replaces a defaults MAP — an empty YAML section means "leave the
		// section as it is", so the base map survives.
		gotNil := deepMerge(base, map[string]any{"sub": nil})
		if !reflect.DeepEqual(gotNil["sub"], map[string]any{"a": 1.0, "b": 2.0}) {
			t.Errorf("deepMerge sub = %v, want the base map kept (nil skipped for map bases)", gotNil["sub"])
		}
		// A nil over a NON-map base still replaces it (whole-subtree
		// semantics unchanged for scalars).
		gotScalarNil := deepMerge(base, map[string]any{"scalar": nil})
		if v, ok := gotScalarNil["scalar"]; !ok || v != nil {
			t.Errorf("deepMerge scalar = %v, want nil (null still replaces a scalar)", gotScalarNil["scalar"])
		}
	})

	t.Run("nil_base_is_tolerated", func(t *testing.T) {
		got := deepMerge(nil, map[string]any{"k": "v"})
		if !reflect.DeepEqual(got, map[string]any{"k": "v"}) {
			t.Errorf("deepMerge(nil, ...) = %v, want map[k:v]", got)
		}
	})
}

func TestLoad_ExplicitMissingPath_Errors(t *testing.T) {
	t.Setenv("AUDIO_SERVER_CONFIG", "")
	missingArg := filepath.Join(t.TempDir(), "arg-nope.yaml")
	missingEnv := filepath.Join(t.TempDir(), "env-nope.yaml")

	t.Run("explicit_arg_missing", func(t *testing.T) {
		t.Setenv("AUDIO_SERVER_CONFIG", missingEnv)
		_, err := Load(missingArg)
		if err == nil || !strings.Contains(err.Error(), "config file not found: "+missingArg) {
			t.Errorf("Load(missing arg) error = %v, want %q", err, "config file not found: "+missingArg)
		}
	})

	t.Run("env_path_missing", func(t *testing.T) {
		t.Setenv("AUDIO_SERVER_CONFIG", missingEnv)
		_, err := Load("")
		if err == nil || !strings.Contains(err.Error(), "config file not found: "+missingEnv) {
			t.Errorf("Load(\"\") with missing env error = %v, want %q", err, "config file not found: "+missingEnv)
		}
	})

	t.Run("arg_wins_over_env", func(t *testing.T) {
		t.Setenv("AUDIO_SERVER_CONFIG", missingEnv)
		path := writeConfig(t, "wake_phrase: \"ArgWins\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(valid arg) with missing env error: %v", err)
		}
		if cfg.WakePhrase != "ArgWins" {
			t.Errorf("WakePhrase = %q, want %q (explicit arg must win)", cfg.WakePhrase, "ArgWins")
		}
	})

	t.Run("env_used_when_no_arg", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"EnvWins\"\n")
		t.Setenv("AUDIO_SERVER_CONFIG", path)
		cfg, err := Load("")
		if err != nil {
			t.Fatalf("Load(\"\") with env set error: %v", err)
		}
		if cfg.WakePhrase != "EnvWins" {
			t.Errorf("WakePhrase = %q, want %q (env must be used when no arg)", cfg.WakePhrase, "EnvWins")
		}
	})
}

func TestLoad_MissingDefaultPath_UsesDefaults(t *testing.T) {
	t.Setenv("AUDIO_SERVER_CONFIG", "")
	t.Chdir(t.TempDir())

	cfg, err := Load("")
	if err != nil {
		t.Fatalf("Load(\"\") with missing default path error: %v", err)
	}
	if !reflect.DeepEqual(cfg, Defaults()) {
		t.Errorf("Load(\"\") with missing default path = %+v, want Defaults()", cfg)
	}

	// The implicit path is CWD-relative: creating config/config.yaml makes
	// Load pick it up.
	if err := os.MkdirAll("config", 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join("config", "config.yaml"), []byte("wake_phrase: \"Implicit\"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err = Load("")
	if err != nil {
		t.Fatalf("Load(\"\") with existing default path error: %v", err)
	}
	if cfg.WakePhrase != "Implicit" {
		t.Errorf("WakePhrase = %q, want %q (implicit config/config.yaml)", cfg.WakePhrase, "Implicit")
	}
	if cfg.API.Port != 8080 {
		t.Errorf("API.Port = %d, want 8080 (merged over defaults)", cfg.API.Port)
	}
}

func TestLoad_EmptyFile_UsesDefaults(t *testing.T) {
	for _, content := range []string{"", "# only a comment\n"} {
		path := writeConfig(t, content)
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(empty file) error: %v", err)
		}
		if !reflect.DeepEqual(cfg, Defaults()) {
			t.Errorf("Load(empty file) = %+v, want Defaults()", cfg)
		}
	}
}

func TestLoad_LegacyCapturePostWindow_WarnsAndIgnores(t *testing.T) {
	logs := captureLogs(t)
	path := writeConfig(t, `
capture:
  post_capture_seconds: 5
wakeword:
  threshold: 0.7
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(legacy capture key) error: %v", err)
	}
	if cfg.Wakeword.Threshold != 0.7 {
		t.Errorf("Wakeword.Threshold = %v, want 0.7 (rest of file still applies)", cfg.Wakeword.Threshold)
	}
	if cfg.WakePhrase != "Hey Jarvis" {
		t.Errorf("WakePhrase = %q, want default", cfg.WakePhrase)
	}
	if !logs.contains("WARN") || !logs.contains("post_capture_seconds") {
		t.Errorf("expected WARN about post_capture_seconds, got %v", logs.lines)
	}
}

func TestLoad_InvalidValues_Error(t *testing.T) {
	path := writeConfig(t, "wakeword:\n  threshold: 1.5\n")
	_, err := Load(path)
	if err == nil || !strings.Contains(err.Error(), "wakeword.threshold") {
		t.Errorf("Load(invalid threshold) error = %v, want error mentioning wakeword.threshold", err)
	}
}

// TestValidate_MicrophoneSampleRate pins finding 10: the whole pipeline
// (wakeword features, VAD, speaker ID, STT) is pinned to 16 kHz and
// nothing resamples, so a microphone.sample_rate of anything else starts
// cleanly yet feeds 48 kHz samples to consumers expecting 16 kHz — the
// wake word never fires, transcripts are garbage, no error is logged.
// Validate rejects it at load time, naming the field and the accepted value.
func TestValidate_MicrophoneSampleRate(t *testing.T) {
	// The default 16000 validates.
	if err := Defaults().Validate(); err != nil {
		t.Fatalf("Defaults().Validate() = %v, want nil", err)
	}
	// 48000 is rejected, naming the field and the accepted value.
	cfg := Defaults()
	cfg.Microphone.SampleRate = 48000
	err := cfg.Validate()
	if err == nil {
		t.Fatal("Validate() = nil with sample_rate 48000, want an error")
	}
	if !strings.Contains(err.Error(), "microphone.sample_rate") || !strings.Contains(err.Error(), "16000") {
		t.Errorf("Validate() error = %q, want it to name microphone.sample_rate and 16000", err)
	}

	// Load level: a user YAML setting 48000 must fail to load.
	path := writeConfig(t, "microphone:\n  enabled: true\n  sample_rate: 48000\n")
	if _, err := Load(path); err == nil {
		t.Error("Load(sample_rate 48000) = nil error, want rejection")
	}
}

// TestLoad_EmptySectionKeepsDefaults pins finding 13: a YAML section with no
// real keys under it (`state:` followed only by a comment, or a nested
// `llm.hermes:` with nothing beneath) parses as a NIL override, and
// deepMerge used to overwrite the defaults map with that nil — Validate saw
// the zero values and accepted them (RecentEventsMax=0: the store keeps no
// events, the TUI/API show empty history; hermes timeout 0). A nil override
// must never wipe a defaults map.
func TestLoad_EmptySectionKeepsDefaults(t *testing.T) {
	path := writeConfig(t, "state:\n  # recent_events_max: 100\n")
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if cfg.State.RecentEventsMax != 50 || cfg.State.RecentErrorsMax != 20 {
		t.Errorf("State = %+v, want the defaults 50/20 (nil override must not wipe the section)", cfg.State)
	}

	path = writeConfig(t, "llm:\n  hermes:\n")
	cfg, err = Load(path)
	if err != nil {
		t.Fatalf("Load(%s) error: %v", path, err)
	}
	if h := cfg.LLM.Hermes; h.SessionID != "audio-server-voice" || h.TimeoutSeconds != 300 || h.EnvFile != "~/hermes.env" {
		t.Errorf("LLM.Hermes = %+v, want the defaults (nil hermes override must not wipe the section)", h)
	}
}

func TestValidate_Ranges(t *testing.T) {
	if err := Defaults().Validate(); err != nil {
		t.Fatalf("Defaults().Validate() = %v, want nil", err)
	}

	invalid := []struct {
		name   string
		mutate func(*Config)
		want   string // substring expected in the error message
	}{
		{"wakeword threshold zero", func(c *Config) { c.Wakeword.Threshold = 0 }, "wakeword.threshold"},
		{"wakeword threshold negative", func(c *Config) { c.Wakeword.Threshold = -0.5 }, "wakeword.threshold"},
		{"wakeword threshold above one", func(c *Config) { c.Wakeword.Threshold = 1.5 }, "wakeword.threshold"},
		{"wakeword cooldown negative", func(c *Config) { c.Wakeword.CooldownSeconds = -0.1 }, "wakeword.cooldown_seconds"},
		{"speaker_id threshold zero", func(c *Config) { c.SpeakerID.AcceptThreshold = 0 }, "speaker_id.accept_threshold"},
		{"speaker_id threshold above one", func(c *Config) { c.SpeakerID.AcceptThreshold = 1.01 }, "speaker_id.accept_threshold"},
		{"vad threshold zero", func(c *Config) { c.Endpointing.VadThreshold = 0 }, "endpointing.vad_threshold"},
		{"vad threshold negative", func(c *Config) { c.Endpointing.VadThreshold = -0.5 }, "endpointing.vad_threshold"},
		{"vad threshold above one", func(c *Config) { c.Endpointing.VadThreshold = 1.5 }, "endpointing.vad_threshold"},
		{"silence above max utterance", func(c *Config) { c.Endpointing.SilenceThresholdSeconds = 31 }, "endpointing.silence_threshold_seconds"},
		{"stt mode unknown", func(c *Config) { c.STT.Mode = "banana" }, "stt.mode"},
		{"stt mode empty", func(c *Config) { c.STT.Mode = "" }, "stt.mode"},
		{"stt probe timeout zero", func(c *Config) { c.STT.ProbeTimeoutSeconds = 0 }, "stt.probe_timeout_seconds"},
		{"stt probe timeout negative", func(c *Config) { c.STT.ProbeTimeoutSeconds = -1 }, "stt.probe_timeout_seconds"},
		{"udp port zero", func(c *Config) { c.UDP.Port = 0 }, "udp.port"},
		{"udp port above 65535", func(c *Config) { c.UDP.Port = 65536 }, "udp.port"},
		{"api port negative", func(c *Config) { c.API.Port = -1 }, "api.port"},
		{"api port above 65535", func(c *Config) { c.API.Port = 70000 }, "api.port"},
		{"silence threshold negative", func(c *Config) { c.Endpointing.SilenceThresholdSeconds = -1 }, "endpointing.silence_threshold_seconds"},
		{"max utterance negative", func(c *Config) { c.Endpointing.MaxUtteranceSeconds = -1 }, "endpointing.max_utterance_seconds"},
		{"max wait for speech negative", func(c *Config) { c.Endpointing.MaxWaitForSpeechSeconds = -1 }, "endpointing.max_wait_for_speech_seconds"},
		{"pre-roll negative", func(c *Config) { c.Endpointing.PreRollSeconds = -1 }, "endpointing.pre_roll_seconds"},
		{"min speech ms negative", func(c *Config) { c.Endpointing.MinSpeechMS = -1 }, "endpointing.min_speech_ms"},
		{"max auto continuations negative", func(c *Config) { c.Endpointing.MaxAutoContinuations = -1 }, "endpointing.max_auto_continuations"},
		{"keyword silence negative", func(c *Config) { c.Semantic.KeywordSilenceSeconds = -1 }, "semantic.keyword_silence_seconds"},
		{"tts synth timeout negative", func(c *Config) { c.TTS.SynthTimeoutSeconds = -1 }, "tts.synth_timeout_seconds"},
		{"orchestrator max devices negative", func(c *Config) { c.Orchestrator.MaxDevices = -1 }, "orchestrator.max_devices"},
		{"orchestrator idle evict negative", func(c *Config) { c.Orchestrator.DeviceIdleEvictSeconds = -1 }, "orchestrator.device_idle_evict_seconds"},
	}
	for _, tt := range invalid {
		t.Run("invalid/"+tt.name, func(t *testing.T) {
			cfg := Defaults()
			tt.mutate(cfg)
			err := cfg.Validate()
			if err == nil {
				t.Fatalf("Validate() = nil, want error mentioning %q", tt.want)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Validate() error = %q, want it to mention %q", err.Error(), tt.want)
			}
		})
	}

	valid := []struct {
		name   string
		mutate func(*Config)
	}{
		{"threshold at one", func(c *Config) { c.Wakeword.Threshold = 1.0 }},
		{"cooldown zero", func(c *Config) { c.Wakeword.CooldownSeconds = 0 }},
		{"accept threshold at one", func(c *Config) { c.SpeakerID.AcceptThreshold = 1.0 }},
		{"vad threshold at one", func(c *Config) { c.Endpointing.VadThreshold = 1.0 }},
		{"vad threshold small", func(c *Config) { c.Endpointing.VadThreshold = 0.01 }},
		{"max auto continuations zero (unlimited)", func(c *Config) { c.Endpointing.MaxAutoContinuations = 0 }},
		{"silence equals max utterance", func(c *Config) {
			c.Endpointing.SilenceThresholdSeconds = 30
			c.Endpointing.MaxUtteranceSeconds = 30
		}},
		{"mode local", func(c *Config) { c.STT.Mode = "local" }},
		{"mode service_strict", func(c *Config) { c.STT.Mode = "service_strict" }},
		{"mode service_with_fallback", func(c *Config) { c.STT.Mode = "service_with_fallback" }},
		{"mode mock", func(c *Config) { c.STT.Mode = "mock" }},
		{"udp port one", func(c *Config) { c.UDP.Port = 1 }},
		{"api port 65535", func(c *Config) { c.API.Port = 65535 }},
		{"zero durations", func(c *Config) {
			c.Endpointing.SilenceThresholdSeconds = 0
			c.Endpointing.MaxUtteranceSeconds = 0
			c.Endpointing.MaxWaitForSpeechSeconds = 0
			c.Endpointing.PreRollSeconds = 0
			c.Endpointing.MinSpeechMS = 0
			c.Endpointing.SpeculativeCloseSeconds = 0
			c.Semantic.KeywordSilenceSeconds = 0
			c.Orchestrator.DeviceIdleEvictSeconds = 0
		}},
		{"orchestrator limits explicit", func(c *Config) {
			c.Orchestrator.MaxDevices = 64
			c.Orchestrator.DeviceIdleEvictSeconds = 90
		}},
	}
	for _, tt := range valid {
		t.Run("valid/"+tt.name, func(t *testing.T) {
			cfg := Defaults()
			tt.mutate(cfg)
			if err := cfg.Validate(); err != nil {
				t.Errorf("Validate() = %v, want nil", err)
			}
		})
	}
}

// TestValidSendModes pins the accepted llm.send_mode values and their order.
func TestValidSendModes(t *testing.T) {
	got := ValidSendModes()
	want := []string{"batch", "steer", "cumulative"}
	if !slices.Equal(got, want) {
		t.Errorf("ValidSendModes() = %v, want %v", got, want)
	}
	// The returned slice must not alias package state: mutating it cannot
	// corrupt later validation.
	got[0] = "mutated"
	if !slices.Equal(ValidSendModes(), want) {
		t.Error("ValidSendModes() result aliases mutable package state")
	}
}

// TestLoad_SendMode pins llm.send_mode: absent → default "steer"; each valid
// value parses; an invalid value errors listing the valid ones (same style
// as the stt.mode validation error); membership is case-sensitive; and an
// explicitly empty send_mode is LEGAL in config — it resolves to "steer"
// downstream (Task 7 wiring), NOT here.
func TestLoad_SendMode(t *testing.T) {
	t.Run("explicit_cumulative_parses", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  send_mode: cumulative\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(send_mode: cumulative) error: %v", err)
		}
		if cfg.LLM.SendMode != "cumulative" {
			t.Errorf("LLM.SendMode = %q, want %q", cfg.LLM.SendMode, "cumulative")
		}
	})

	t.Run("explicit_batch_parses", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  send_mode: batch\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(send_mode: batch) error: %v", err)
		}
		if cfg.LLM.SendMode != "batch" {
			t.Errorf("LLM.SendMode = %q, want %q", cfg.LLM.SendMode, "batch")
		}
	})

	t.Run("invalid_errors_listing_valid_values", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  send_mode: turbo\n")
		_, err := Load(path)
		if err == nil {
			t.Fatal("Load(send_mode: turbo) = nil, want error")
		}
		for _, want := range []string{"llm.send_mode", "batch", "steer", "cumulative", "turbo"} {
			if !strings.Contains(err.Error(), want) {
				t.Errorf("error = %q, want it to mention %q", err.Error(), want)
			}
		}
	})

	t.Run("case_sensitive", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  send_mode: Steer\n")
		_, err := Load(path)
		if err == nil {
			t.Fatal("Load(send_mode: Steer) = nil, want error (membership is case-sensitive)")
		}
		if !strings.Contains(err.Error(), "llm.send_mode") {
			t.Errorf("error = %q, want it to mention llm.send_mode", err.Error())
		}
	})

	t.Run("explicit_empty_is_legal_and_kept", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  send_mode: \"\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(send_mode: \"\") error: %v, want nil (empty resolves downstream)", err)
		}
		if cfg.LLM.SendMode != "" {
			t.Errorf("LLM.SendMode = %q, want %q (config must NOT resolve empty to steer)", cfg.LLM.SendMode, "")
		}
	})

	t.Run("absent_defaults_to_steer", func(t *testing.T) {
		// The llm section present without send_mode, and no llm section at
		// all, both keep the built-in default "steer".
		path := writeConfig(t, "llm:\n  enabled: true\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(llm without send_mode) error: %v", err)
		}
		if cfg.LLM.SendMode != "steer" {
			t.Errorf("LLM.SendMode = %q, want %q (built-in default)", cfg.LLM.SendMode, "steer")
		}
		if Defaults().LLM.SendMode != "steer" {
			t.Errorf("Defaults().LLM.SendMode = %q, want %q", Defaults().LLM.SendMode, "steer")
		}
	})
}

// TestLoad_HermesDefaults pins the llm.hermes defaults: absent hermes block →
// session_id "audio-server-voice", timeout_seconds 300, env_file
// "~/hermes.env", and base_url/model empty (the shipped config/config.yaml
// supplies them; empty base_url with streaming on is the "not configured"
// state handled in Task 7, not here).
func TestLoad_HermesDefaults(t *testing.T) {
	check := func(t *testing.T, h HermesConfig) {
		t.Helper()
		if h.SessionID != "audio-server-voice" {
			t.Errorf("Hermes.SessionID = %q, want %q", h.SessionID, "audio-server-voice")
		}
		if h.TimeoutSeconds != 300 {
			t.Errorf("Hermes.TimeoutSeconds = %d, want 300", h.TimeoutSeconds)
		}
		if h.EnvFile != "~/hermes.env" {
			t.Errorf("Hermes.EnvFile = %q, want %q", h.EnvFile, "~/hermes.env")
		}
		if h.BaseURL != "" {
			t.Errorf("Hermes.BaseURL = %q, want %q (default empty)", h.BaseURL, "")
		}
		if h.Model != "" {
			t.Errorf("Hermes.Model = %q, want %q (default empty)", h.Model, "")
		}
	}

	t.Run("absent_block", func(t *testing.T) {
		path := writeConfig(t, "llm:\n  enabled: true\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(llm without hermes) error: %v", err)
		}
		check(t, cfg.LLM.Hermes)
	})

	t.Run("no_llm_section", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"NoLLM\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(no llm section) error: %v", err)
		}
		check(t, cfg.LLM.Hermes)
	})

	t.Run("defaults_function", func(t *testing.T) {
		check(t, Defaults().LLM.Hermes)
	})
}

// TestLoad_HermesBlock pins that explicit llm.hermes values parse through
// the normal defaults-merge path, siblings keep their defaults, and the
// timeout is NOT clamped here (>= 300 s clamping happens in Task 7 wiring).
func TestLoad_HermesBlock(t *testing.T) {
	path := writeConfig(t, `
llm:
  hermes:
    base_url: "http://127.0.0.1:8642/v1"
    model: "qwen-voice"
    session_id: "custom-session"
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(hermes block) error: %v", err)
	}
	if cfg.LLM.Hermes.BaseURL != "http://127.0.0.1:8642/v1" {
		t.Errorf("Hermes.BaseURL = %q, want %q", cfg.LLM.Hermes.BaseURL, "http://127.0.0.1:8642/v1")
	}
	if cfg.LLM.Hermes.Model != "qwen-voice" {
		t.Errorf("Hermes.Model = %q, want %q", cfg.LLM.Hermes.Model, "qwen-voice")
	}
	if cfg.LLM.Hermes.SessionID != "custom-session" {
		t.Errorf("Hermes.SessionID = %q, want %q", cfg.LLM.Hermes.SessionID, "custom-session")
	}
	// Untouched siblings inside the hermes block keep their defaults.
	if cfg.LLM.Hermes.TimeoutSeconds != 300 {
		t.Errorf("Hermes.TimeoutSeconds = %d, want 300 (untouched default)", cfg.LLM.Hermes.TimeoutSeconds)
	}
	if cfg.LLM.Hermes.EnvFile != "~/hermes.env" {
		t.Errorf("Hermes.EnvFile = %q, want %q (untouched default)", cfg.LLM.Hermes.EnvFile, "~/hermes.env")
	}

	// A sub-300 timeout is accepted as-is: clamping is Task 7 wiring, NOT
	// config validation.
	path2 := writeConfig(t, "llm:\n  hermes:\n    timeout_seconds: 1\n")
	cfg2, err := Load(path2)
	if err != nil {
		t.Fatalf("Load(timeout_seconds: 1) error: %v, want nil (no clamping in config)", err)
	}
	if cfg2.LLM.Hermes.TimeoutSeconds != 1 {
		t.Errorf("Hermes.TimeoutSeconds = %d, want 1 (validated as-is, clamped downstream)", cfg2.LLM.Hermes.TimeoutSeconds)
	}
}

func TestLoad_TTSDdefaults(t *testing.T) {
	check := func(t *testing.T, tt TTSConfig) {
		t.Helper()
		if tt.Enabled {
			t.Error("TTS.Enabled = true, want false (opt-in)")
		}
		if tt.TimeoutSeconds != 120 {
			t.Errorf("TTS.TimeoutSeconds = %d, want 120", tt.TimeoutSeconds)
		}
		if tt.BaseURL != "" || tt.Model != "" || tt.Voice != "" || tt.Language != "" {
			t.Errorf("TTS base_url/model/voice/language = %q/%q/%q/%q, want all empty defaults", tt.BaseURL, tt.Model, tt.Voice, tt.Language)
		}
		if tt.API != "" {
			t.Errorf("TTS.API = %q, want empty default (native dialect)", tt.API)
		}
		if tt.Steps != 0 || tt.StepsRest != 0 {
			t.Errorf("TTS steps/steps_rest = %d/%d, want 0/0 (absent = server default; steps_rest 0 falls back to steps)", tt.Steps, tt.StepsRest)
		}
	}

	t.Run("absent_block", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"NoTTS\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(no tts section) error: %v", err)
		}
		check(t, cfg.TTS)
	})

	t.Run("defaults_function", func(t *testing.T) {
		check(t, Defaults().TTS)
	})
}

func TestLoad_TTSBlock(t *testing.T) {
	path := writeConfig(t, `
tts:
  enabled: true
  api: "openai"
  base_url: "http://127.0.0.1:7788/v1"
  model: "supertonic-3"
  voice: "F1"
  language: "fi"
  steps: 4
  steps_rest: 8
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(tts block) error: %v", err)
	}
	if cfg.TTS.API != "openai" {
		t.Errorf("TTS.API = %q, want %q (the wire dialect)", cfg.TTS.API, "openai")
	}
	if !cfg.TTS.Enabled || cfg.TTS.BaseURL != "http://127.0.0.1:7788/v1" || cfg.TTS.Model != "supertonic-3" || cfg.TTS.Voice != "F1" || cfg.TTS.Language != "fi" {
		t.Errorf("TTS = %+v, want the explicit block parsed", cfg.TTS)
	}
	if cfg.TTS.Steps != 4 || cfg.TTS.StepsRest != 8 {
		t.Errorf("TTS steps/steps_rest = %d/%d, want 4/8 (first chunk at steps, later chunks at the higher-quality steps_rest)", cfg.TTS.Steps, cfg.TTS.StepsRest)
	}
	if cfg.TTS.TimeoutSeconds != 120 {
		t.Errorf("TTS.TimeoutSeconds = %d, want 120 (untouched default)", cfg.TTS.TimeoutSeconds)
	}
}

func TestValidate_TTS(t *testing.T) {
	base := Defaults()
	base.TTS.Enabled = true
	base.TTS.BaseURL = ""
	if err := base.Validate(); err == nil {
		t.Error("want error when tts.enabled without tts.base_url")
	} else if !strings.Contains(err.Error(), "tts.base_url") {
		t.Errorf("error %q must name the tts.base_url key", err)
	}
	base.TTS.BaseURL = "http://127.0.0.1:7788/v1"
	if err := base.Validate(); err == nil {
		t.Error("want error when tts.enabled without tts.model")
	} else if !strings.Contains(err.Error(), "tts.model") {
		t.Errorf("error %q must name the tts.model key", err)
	}
	base.TTS.Model = "supertonic-3"
	if err := base.Validate(); err != nil {
		t.Errorf("enabled tts with base_url+model must validate, got %v", err)
	}
	d := Defaults()
	d.TTS.TimeoutSeconds = -1
	if err := d.Validate(); err == nil {
		t.Error("want error for negative tts.timeout_seconds")
	}
}

func TestValidate_TTSAPI(t *testing.T) {
	enabled := func(api string) *Config {
		cfg := Defaults()
		cfg.TTS.Enabled = true
		cfg.TTS.BaseURL = "http://127.0.0.1:7788/v1"
		cfg.TTS.Model = "supertonic-3"
		cfg.TTS.API = api
		return cfg
	}
	for _, api := range []string{"", "native", "openai"} {
		if err := enabled(api).Validate(); err != nil {
			t.Errorf("api %q must validate, got %v", api, err)
		}
	}
	err := enabled("bogus").Validate()
	if err == nil {
		t.Fatal("want error for an unknown tts.api dialect")
	}
	if !strings.Contains(err.Error(), "tts.api") || !strings.Contains(err.Error(), "bogus") {
		t.Errorf("error %q must name tts.api and the offending value", err)
	}
}

func TestLoad_TelegramDefaults(t *testing.T) {
	check := func(t *testing.T, tg TelegramConfig) {
		t.Helper()
		if tg.Enabled {
			t.Error("Telegram.Enabled = true, want false (opt-in)")
		}
		if tg.BotTokenEnv != "TELEGRAM_BOT_TOKEN" {
			t.Errorf("Telegram.BotTokenEnv = %q, want TELEGRAM_BOT_TOKEN", tg.BotTokenEnv)
		}
		if tg.BaseURL != "https://api.telegram.org" {
			t.Errorf("Telegram.BaseURL = %q, want https://api.telegram.org", tg.BaseURL)
		}
		if tg.ChatID != "" {
			t.Errorf("Telegram.ChatID = %q, want empty default", tg.ChatID)
		}
	}

	t.Run("absent_block", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"NoTG\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(no telegram section) error: %v", err)
		}
		check(t, cfg.Telegram)
	})

	t.Run("defaults_function", func(t *testing.T) {
		check(t, Defaults().Telegram)
	})
}

func TestLoad_TelegramBlock(t *testing.T) {
	path := writeConfig(t, `
telegram:
  enabled: true
  bot_token_env: "TG_TOKEN_FILE_X"
  chat_id: "42"
  base_url: "http://127.0.0.1:9/"
`)
	cfg, err := Load(path)
	if err != nil {
		t.Fatalf("Load(telegram block) error: %v", err)
	}
	if !cfg.Telegram.Enabled || cfg.Telegram.BotTokenEnv != "TG_TOKEN_FILE_X" || cfg.Telegram.ChatID != "42" || cfg.Telegram.BaseURL != "http://127.0.0.1:9/" {
		t.Errorf("Telegram = %+v, want the explicit block parsed", cfg.Telegram)
	}
}

func TestValidate_Telegram(t *testing.T) {
	base := Defaults()
	base.Telegram.Enabled = true
	base.Telegram.ChatID = ""
	if err := base.Validate(); err == nil {
		t.Error("want error when telegram.enabled without telegram.chat_id")
	} else if !strings.Contains(err.Error(), "telegram.chat_id") {
		t.Errorf("error %q must name the telegram.chat_id key", err)
	}
	base.Telegram.ChatID = "42"
	if err := base.Validate(); err != nil {
		t.Errorf("enabled telegram with chat_id must validate, got %v", err)
	}
	d := Defaults()
	d.Telegram.Enabled = true
	d.Telegram.ChatID = "42"
	d.Telegram.BotTokenEnv = ""
	if err := d.Validate(); err == nil {
		t.Error("want error when telegram.enabled without telegram.bot_token_env")
	}
}

func TestLoad_DevicesMap(t *testing.T) {
	t.Run("absent_defaults_empty", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"NoDevices\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(no devices) error: %v", err)
		}
		if len(cfg.Devices) != 0 {
			t.Errorf("Devices = %v, want empty (metadata is config-only)", cfg.Devices)
		}
	})

	t.Run("partial_entries_never_crash", func(t *testing.T) {
		path := writeConfig(t, `
devices:
  mic-local:
    name: "Kitchen sat"
    location: "kitchen"
  udp-1:
    name: "Hallway"
`)
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(devices) error: %v", err)
		}
		if got := cfg.Devices["mic-local"]; got.Name != "Kitchen sat" || got.Location != "kitchen" {
			t.Errorf("mic-local = %+v", got)
		}
		if got := cfg.Devices["udp-1"]; got.Name != "Hallway" || got.Location != "" {
			t.Errorf("partial udp-1 = %+v, want name kept, location empty", got)
		}
	})
}

// The diagnostics bundle root defaults to "diagnostics" (CWD-relative by
// convention) and must never be empty — the writer would otherwise write
// bundles into "".
func TestDiagnosticsDir_DefaultAndValidation(t *testing.T) {
	cfg := Defaults()
	if cfg.Diagnostics.Dir != "diagnostics" {
		t.Errorf("default diagnostics.dir = %q, want %q", cfg.Diagnostics.Dir, "diagnostics")
	}
	if err := cfg.Validate(); err != nil {
		t.Errorf("Defaults().Validate() = %v, want nil", err)
	}
	for _, bad := range []string{"", "   "} {
		cfg := Defaults()
		cfg.Diagnostics.Dir = bad
		err := cfg.Validate()
		if err == nil || !strings.Contains(err.Error(), "diagnostics.dir") {
			t.Errorf("Validate(dir=%q) = %v, want diagnostics.dir error", bad, err)
		}
	}
}

// TestTTSStartScript pins the shipped TTS-server start wrapper:
// config/config.yaml's tts comment points operators at
// scripts/audio-cpp-tts.sh, and the wrapper must be directly executable
// (git mode 100755, not 100644) so ./scripts/audio-cpp-tts.sh works as
// the docs state. The shebang and the config reference are pinned in the
// same test — the eager-load + warmup start path must stay discoverable.
func TestTTSStartScript_ExecutableAndReferenced(t *testing.T) {
	script := filepath.Join("..", "..", "scripts", "audio-cpp-tts.sh")
	info, err := os.Stat(script)
	if err != nil {
		// The nix sandbox filters scripts/ out of the module source (flake
		// goSrc), so the whole directory is absent there — the documented
		// asset-skip pattern. A wrapper DELETED from a real checkout still
		// fails: scripts/ exists, only the file does not.
		if _, dirErr := os.Stat(filepath.Join("..", "..", "scripts")); os.IsNotExist(dirErr) {
			t.Skip("scripts/ absent (nix sandbox): wrapper pin runs in the working tree")
		}
		t.Fatalf("stat %s: %v (the wrapper must ship with the repo)", script, err)
	}
	if info.IsDir() {
		t.Fatalf("%s is a directory, want the wrapper script", script)
	}
	if perm := info.Mode().Perm(); perm&0o111 == 0 {
		t.Errorf("%s mode = %v, want the executable bit set (./scripts/audio-cpp-tts.sh must run directly)", script, info.Mode())
	}

	raw, err := os.ReadFile(script)
	if err != nil {
		t.Fatalf("read %s: %v", script, err)
	}
	if !strings.HasPrefix(string(raw), "#!/usr/bin/env bash\n") {
		t.Errorf("%s must start with the env-bash shebang", script)
	}

	cfgRaw, err := os.ReadFile(filepath.Join("..", "..", "config", "config.yaml"))
	if err != nil {
		t.Fatalf("read config/config.yaml: %v", err)
	}
	if !strings.Contains(string(cfgRaw), "scripts/audio-cpp-tts.sh") {
		t.Error("config/config.yaml no longer references scripts/audio-cpp-tts.sh (the documented start path)")
	}
}

// The speak-back worker holds the half-duplex gate from its first enqueued
// audio, so a TTS server that hangs on a LATER chunk mutes every device for
// the synthesis timeout's whole duration. tts.synth_timeout_seconds bounds
// ONE Synthesize call; the shipped default is 30 s (the tts client's own
// timeout clamps up to 120 s — far too long for the gate).
func TestLoad_TTSSynthTimeout(t *testing.T) {
	const minimal = "tts:\n  enabled: true\n  base_url: http://127.0.0.1:1\n  model: m\n"
	t.Run("absent_uses_default_30", func(t *testing.T) {
		cfg, err := Load(writeConfig(t, minimal))
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		if cfg.TTS.SynthTimeoutSeconds != 30 {
			t.Errorf("TTS.SynthTimeoutSeconds = %d, want the default 30", cfg.TTS.SynthTimeoutSeconds)
		}
	})
	t.Run("explicit_value_wins", func(t *testing.T) {
		cfg, err := Load(writeConfig(t, minimal+"  synth_timeout_seconds: 5\n"))
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		if cfg.TTS.SynthTimeoutSeconds != 5 {
			t.Errorf("TTS.SynthTimeoutSeconds = %d, want 5", cfg.TTS.SynthTimeoutSeconds)
		}
	})
	t.Run("negative_rejected", func(t *testing.T) {
		_, err := Load(writeConfig(t, minimal+"  synth_timeout_seconds: -1\n"))
		if err == nil || !strings.Contains(err.Error(), "tts.synth_timeout_seconds") {
			t.Errorf("Load(negative synth_timeout_seconds) error = %v, want an error mentioning tts.synth_timeout_seconds", err)
		}
	})
}

// TestLoad_OrchestratorKeys pins the orchestrator device-table bound keys:
// explicit values parse through the normal defaults-merge path; absent keys
// resolve to the built-in defaults (16 devices, 30 s idle).
func TestLoad_OrchestratorKeys(t *testing.T) {
	t.Run("explicit_block", func(t *testing.T) {
		path := writeConfig(t, `
orchestrator:
  max_devices: 4
  device_idle_evict_seconds: 12.5
`)
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load: %v", err)
		}
		if cfg.Orchestrator.MaxDevices != 4 {
			t.Errorf("MaxDevices = %d, want 4", cfg.Orchestrator.MaxDevices)
		}
		if cfg.Orchestrator.DeviceIdleEvictSeconds != 12.5 {
			t.Errorf("DeviceIdleEvictSeconds = %v, want 12.5", cfg.Orchestrator.DeviceIdleEvictSeconds)
		}
	})
	t.Run("absent_block_defaults", func(t *testing.T) {
		path := writeConfig(t, "wake_phrase: \"NoLimits\"\n")
		cfg, err := Load(path)
		if err != nil {
			t.Fatalf("Load(no orchestrator section) error: %v", err)
		}
		if cfg.Orchestrator.MaxDevices != 16 || cfg.Orchestrator.DeviceIdleEvictSeconds != 30.0 {
			t.Errorf("Orchestrator = %+v, want defaults {MaxDevices:16 DeviceIdleEvictSeconds:30}", cfg.Orchestrator)
		}
	})
}
